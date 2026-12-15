"""Freeze P14 BANKING77 experiment inputs before selection or training exists."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

import datasets
from huggingface_hub import HfApi, hf_hub_download
import torch
import transformers


MODEL = "HuggingFaceTB/SmolLM2-135M"
MODEL_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATASET = "PolyAI/banking77"
DATASET_REV = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
MANIFEST = Path(__file__).with_suffix(".json")
SEED = 1487


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def index_record(values):
    indices = values.sort().values.numpy().astype("<i8", copy=False)
    return {"count": len(indices), "sha256": digest(indices.tobytes())}


def freeze(cache_dir):
    api = HfApi()
    model = api.model_info(MODEL, revision=MODEL_REV)
    dataset = api.dataset_info(DATASET, revision=DATASET_REV)
    if (model.sha, model.card_data.license, dataset.sha, dataset.card_data.license) != (
        MODEL_REV, "apache-2.0", DATASET_REV, ["cc-by-4.0"]
    ):
        raise ValueError("model or dataset identity changed")

    files = {
        split: hf_hub_download(DATASET, f"data/{split}-00000-of-00001.parquet",
                               revision=DATASET_REV, repo_type="dataset", cache_dir=cache_dir)
        for split in ("train", "test")
    }
    data = datasets.load_dataset("parquet", data_files=files, cache_dir=cache_dir)
    permutation = torch.randperm(len(data["train"]), generator=torch.Generator().manual_seed(SEED))
    # Reserve validation first, then use at most 20,000 remaining training rows.
    validation = permutation[:1000]
    pool = permutation[1000:21000]
    first = pool.sort().values[:100].tolist()
    return {
        "model": {"name": MODEL, "revision": MODEL_REV, "license": "Apache-2.0", "parameters": "135M"},
        "dataset": {"name": DATASET, "revision": DATASET_REV, "license": "CC BY 4.0", "config": "default"},
        "split_seed": SEED,
        "pool": index_record(pool),
        "validation": index_record(validation),
        "held_out": index_record(torch.arange(len(data["test"]))),
        "pool_first_100_text_sha256": digest("".join(data["train"][first]["text"]).encode("utf-8")),
        "training": {
            "subset_sizes": [500, 2000],
            "seeds": [0, 1, 2],
            "epochs": 1,
            "max_steps": 250,
            "batch_size": 8,
            "optimizer": "AdamW",
            "dtype": "float32",
            "learning_rate": 0.001,
            "max_sequence_length": 32,
            "lora_rank": 4,
            "lora_target": "lm_head only, frozen backbone",
            "label_scoring": "highest next-token logit over the 77 fixed label tokens",
            "label_token_rule": "map dataset integer labels 0-76 to model token IDs 100-176 respectively",
        },
        "metric": "held-out accuracy, mean and sample standard deviation over seeds",
        "methods": ["random", "embedding diversity", "gradient similarity", "information-based logdet"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--cache-dir")
    args = parser.parse_args()
    protocol = freeze(args.cache_dir)
    if args.check:
        saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if protocol != saved["protocol"]:
            raise SystemExit("FAIL: frozen inputs do not match")
        print("PASS: frozen P14 revisions and hashes")
    else:
        manifest = {
            "protocol": protocol,
            "freezer": {"cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()),
                        "python": platform.python_version(), "torch": torch.__version__,
                        "datasets": datasets.__version__, "transformers": transformers.__version__},
            "budget_estimate": {
                "cpu": "AMD Ryzen 7 4800H, 4 Torch threads",
                "measured_steps": 20,
                "measured_seconds": 8.82,
                "projected_250_steps_seconds": 110.25,
                "planned_cpu_training_limit_seconds": 1800,
                "method": "Synthetic 8x32-token batches at the pinned model configuration and float32. "
                          "Timed frozen-backbone forward and rank-4 label-head AdamW updates; "
                          "excludes downloads, tokenization and evaluation.",
            },
        }
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
