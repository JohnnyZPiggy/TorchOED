"""Run the P14 BANKING77 token-budget selection benchmark under protocol v2 (#1790)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import datasets
from huggingface_hub import hf_hub_download
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.p14.cases import DATASET, DATASET_REV, MANIFEST, MODEL, MODEL_REV, SEED, freeze
from benchmarks.p14.run import (
    DEFAULT_CACHE,
    EXPECTED_HASHES,
    MAX_SEQ_LEN,
    OUT_DIR_V2,
    SVD_DIM,
    _extract_features,
    _logdet_obj,
    _rss_mb,
    _tensor_le_sha256,
    _train_linear_probe,
)
import torchoed
from torchoed.selection import select_subset_budget

OUT_DIR = ROOT / "reports" / "p14-w87-cost"


def _pool_token_costs(cache_dir: Path) -> torch.Tensor:
    train_pq = hf_hub_download(
        DATASET,
        "data/train-00000-of-00001.parquet",
        revision=DATASET_REV,
        repo_type="dataset",
        cache_dir=str(cache_dir),
    )
    data = datasets.load_dataset("parquet", data_files={"train": train_pq}, cache_dir=str(cache_dir))
    perm = torch.randperm(len(data["train"]), generator=torch.Generator().manual_seed(SEED))
    pool_idx = perm[1000:21000].sort().values.tolist()
    texts = data["train"][pool_idx]["text"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, cache_dir=str(cache_dir))
    enc = tokenizer(texts, truncation=True, max_length=MAX_SEQ_LEN, padding=False)
    return torch.tensor([len(ids) for ids in enc["input_ids"]], dtype=torch.float64)


def _select_random_budget(costs: torch.Tensor, budget: float, seed: int) -> torch.Tensor:
    order = torch.randperm(len(costs), generator=torch.Generator().manual_seed(seed)).tolist()
    chosen: list[int] = []
    used = 0.0
    c_list = costs.tolist()
    for idx in order:
        ci = c_list[idx]
        if used + ci <= budget:
            chosen.append(idx)
            used += ci
    return torch.tensor(chosen, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t_all = time.perf_counter()

    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if freeze(str(args.cache_dir)) != saved["protocol"]:
        raise RuntimeError("Frozen P14 manifest mismatch; aborting.")
    print("[integrity] PASS", flush=True)

    v2_meta = json.loads((OUT_DIR_V2 / "results.json").read_text(encoding="utf-8"))
    alpha = float(v2_meta["selected_alpha"])

    data = _extract_features(args.cache_dir)
    for split, expected in EXPECTED_HASHES.items():
        actual = _tensor_le_sha256(data[{"pool": "h_pool", "validation": "h_val", "held_out": "h_test"}[split]])
        if actual != expected:
            raise RuntimeError(f"Cached feature hash mismatch for {split}: {actual} != {expected}")

    h_pool, y_pool = data["h_pool"], data["y_pool"]
    h_val, y_val = data["h_val"], data["y_val"]
    h_test, y_test = data["h_test"], data["y_test"]

    u_pool = F.normalize(h_pool.to(torch.float64), p=2, dim=-1)
    u_centered = u_pool - u_pool.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(u_centered, full_matrices=False)
    X_svd = (u_centered @ Vh[:SVD_DIM].T).contiguous()

    zp_raw = h_pool.to(torch.float64)
    mu = zp_raw.mean(dim=0, keepdim=True)
    sd = zp_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
    z_pool = (zp_raw - mu) / sd
    z_val = (h_val.to(torch.float64) - mu) / sd
    z_test = (h_test.to(torch.float64) - mu) / sd

    costs = _pool_token_costs(args.cache_dir)
    mean_c = float(costs.mean().item())
    print(f"[costs] n={len(costs)} min={costs.min().item():.0f} max={costs.max().item():.0f} mean={mean_c:.4f}", flush=True)

    runs: list[dict] = []
    for k_ref in (500, 2000):
        C = float(k_ref * mean_c)
        k_card = int(math.floor(C / mean_c))
        print(f"\n[budget] k_ref={k_ref} C={C:.4f} k_card={k_card}", flush=True)

        for seed in (0, 1, 2):
            t0 = time.perf_counter()
            sub = _select_random_budget(costs, C, seed)
            sel_s = time.perf_counter() - t0
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, alpha)
            runs.append({
                "method": "random_budget", "k_ref": k_ref, "C": C, "seed": seed,
                "subset_size": int(sub.numel()), "total_cost": float(costs[sub].sum().item()),
                "psi": _logdet_obj(X_svd, sub), "upper": None, "gap": None,
                "selection_seconds": sel_s, "training_seconds": tr["train_seconds"],
                "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], "peak_rss_mb": _rss_mb(),
            })
            print(f"  random_budget seed={seed}: |S|={sub.numel()} sum_c={costs[sub].sum().item():.0f} acc={tr['held_out_acc']:.4f}", flush=True)

        t0 = time.perf_counter()
        sub_card = torchoed.select_subset(X_svd, k_card, ridge=1.0, criterion="D")["subset"].to(torch.long)
        sel_card_s = time.perf_counter() - t0
        tr_card = _train_linear_probe(z_pool[sub_card], y_pool[sub_card], z_val, y_val, z_test, y_test, alpha)
        runs.append({
            "method": "logdet_card", "k_ref": k_ref, "C": C, "seed": None,
            "subset_size": int(sub_card.numel()), "total_cost": float(costs[sub_card].sum().item()),
            "psi": _logdet_obj(X_svd, sub_card), "upper": None, "gap": None,
            "selection_seconds": sel_card_s, "training_seconds": tr_card["train_seconds"],
            "held_out_acc": tr_card["held_out_acc"], "val_acc": tr_card["val_acc"], "peak_rss_mb": _rss_mb(),
        })
        print(f"  logdet_card:   |S|={sub_card.numel()} sum_c={costs[sub_card].sum().item():.0f} acc={tr_card['held_out_acc']:.4f} sel={sel_card_s:.2f}s", flush=True)

        t0 = time.perf_counter()
        res_bud = select_subset_budget(X_svd, costs, C, ridge=1.0)
        sel_bud_s = time.perf_counter() - t0
        sub_bud = res_bud["subset"].to(torch.long)
        tr_bud = _train_linear_probe(z_pool[sub_bud], y_pool[sub_bud], z_val, y_val, z_test, y_test, alpha)
        runs.append({
            "method": "logdet_budget", "k_ref": k_ref, "C": C, "seed": None,
            "subset_size": int(sub_bud.numel()), "total_cost": float(res_bud["cost"]),
            "psi": float(res_bud["value"]), "upper": float(res_bud["upper"]), "gap": float(res_bud["gap"]),
            "selection_seconds": sel_bud_s, "training_seconds": tr_bud["train_seconds"],
            "held_out_acc": tr_bud["held_out_acc"], "val_acc": tr_bud["val_acc"], "peak_rss_mb": _rss_mb(),
        })
        print(f"  logdet_budget: |S|={sub_bud.numel()} sum_c={res_bud['cost']:.0f} acc={tr_bud['held_out_acc']:.4f} "
              f"psi={res_bud['value']:.3f} upper={res_bud['upper']:.3f} ratio={res_bud['value']/res_bud['upper']:.4f} sel={sel_bud_s:.2f}s", flush=True)

    total_s = time.perf_counter() - t_all
    main_sha = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=str(ROOT), text=True).strip()
    env = {
        "cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()),
        "torch_threads": args.threads,
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "main_sha": main_sha,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "protocol": "v2",
        "selected_alpha": alpha,
        "cost_stats": {"mean": mean_c, "min": float(costs.min().item()), "max": float(costs.max().item())},
        "environment": env,
        "feature_hashes_sha256_f32le": EXPECTED_HASHES,
        "total_wall_seconds": total_s,
        "runs": runs,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {total_s:.2f}s -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
