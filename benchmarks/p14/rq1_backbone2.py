"""Phase S RQ1 second frozen backbone: all-MiniLM-L6-v2 on BANKING77 + LEDGAR (#2305)."""
from __future__ import annotations

import json, platform, subprocess, sys, time
from pathlib import Path

import datasets, torch, transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from benchmarks.p14.cases import DATASET as B77_DATASET, DATASET_REV as B77_REV, MANIFEST, SEED, index_record
from benchmarks.p14.rq1 import KS, SEEDS, _eval_dataset
from benchmarks.p14.rq1_prospective import _cpu_model, _score_predictions
from benchmarks.p14.rq1_prospective_3 import (
    CONFIG as LEDGAR_CONFIG, DATASET as LEDGAR_DATASET, EXPECTED_INDEX_SHA as LEDGAR_INDEX_SHA,
    LICENSE as LEDGAR_LICENSE, NUM_CLASSES as LEDGAR_CLASSES, REV as LEDGAR_REV,
)
from benchmarks.p14.run import DEFAULT_CACHE, MAX_SEQ_LEN, _tensor_le_sha256

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_LICENSE = "apache-2.0"
B77_LICENSE = "cc-by-4.0"
B77_CLASSES = 77
OUT_DIR = ROOT / "reports" / "s-rq1-backbone2"
CMD = r"..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_backbone2.py"


def _mean_pool(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-9)


def _load_b77_splits(cache_dir: Path) -> tuple[dict, dict[str, str]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["protocol"]
    files = {
        sp: hf_hub_download(B77_DATASET, f"data/{sp}-00000-of-00001.parquet", revision=B77_REV, repo_type="dataset", cache_dir=str(cache_dir))
        for sp in ("train", "test")
    }
    ds = datasets.load_dataset("parquet", data_files=files, cache_dir=str(cache_dir))
    perm = torch.randperm(len(ds["train"]), generator=torch.Generator().manual_seed(SEED))
    val_t, pool_t, test_t = perm[:1000], perm[1000:21000], torch.arange(len(ds["test"]))
    sha_out = {}
    for name, idx_t in (("pool", pool_t), ("validation", val_t), ("held_out", test_t)):
        rec = index_record(idx_t)
        if rec["sha256"] != manifest[name]["sha256"]:
            raise RuntimeError(f"BANKING77 {name} index hash mismatch: {rec['sha256']}")
        sha_out[name] = rec["sha256"]
    val_idx = val_t.sort().values.tolist()
    pool_idx = pool_t.sort().values.tolist()
    splits = {
        "pool": (ds["train"][pool_idx]["text"], torch.tensor(ds["train"][pool_idx]["label"], dtype=torch.long)),
        "validation": (ds["train"][val_idx]["text"], torch.tensor(ds["train"][val_idx]["label"], dtype=torch.long)),
        "held_out": (list(ds["test"]["text"]), torch.tensor(ds["test"]["label"], dtype=torch.long)),
    }
    return splits, sha_out


def _load_ledgar_splits(cache_dir: Path) -> tuple[dict, dict[str, str]]:
    ds = datasets.load_dataset(LEDGAR_DATASET, LEDGAR_CONFIG, revision=LEDGAR_REV, cache_dir=str(cache_dir))
    pool_t = torch.randperm(len(ds["train"]), generator=torch.Generator().manual_seed(SEED))[: min(15000, len(ds["train"]))]
    ptest = torch.randperm(len(ds["test"]), generator=torch.Generator().manual_seed(SEED))
    val_t, test_t = ptest[:1000], ptest[1000 : 1000 + min(4500, len(ds["test"]) - 1000)]
    for name, idx_t in (("pool", pool_t), ("validation", val_t), ("held_out", test_t)):
        rec = index_record(idx_t)
        if rec["sha256"] != LEDGAR_INDEX_SHA[name]:
            raise RuntimeError(f"LEDGAR {name} index hash mismatch: {rec['sha256']}")

    def _rows(split_name: str, idx_t: torch.Tensor):
        sub = ds[split_name].select(idx_t.sort().values.tolist())
        return list(sub["text"]), torch.tensor(sub["label"], dtype=torch.long)

    return {"pool": _rows("train", pool_t), "validation": _rows("test", val_t), "held_out": _rows("test", test_t)}, dict(LEDGAR_INDEX_SHA)


def _extract(tag: str, dataset_rev: str, splits_fn, cache_dir: Path, tok, model, batch_size: int = 128) -> dict:
    feat_path = cache_dir / f"minilm_{tag}_features.pt"
    if feat_path.exists():
        cached = torch.load(feat_path, map_location="cpu", weights_only=False)
        if cached.get("model_rev") == MODEL_REV and cached.get("dataset_rev") == dataset_rev:
            print(f"[{tag}] loaded cached {feat_path.name}", flush=True)
            return cached
    splits, index_shas = splits_fn(cache_dir)
    t0, c0, feats = time.perf_counter(), time.process_time(), {}
    with torch.inference_mode():
        for sp, (texts, _) in splits.items():
            chunks = []
            for start in range(0, len(texts), batch_size):
                enc = tok(texts[start : start + batch_size], truncation=True, max_length=MAX_SEQ_LEN, padding=True, return_tensors="pt")
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                chunks.append(_mean_pool(out.last_hidden_state, enc["attention_mask"]).to(torch.float32).cpu())
            feats[sp] = torch.cat(chunks, dim=0).contiguous()
            print(f"[{tag}] {sp}: {tuple(feats[sp].shape)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    payload = {
        "model_rev": MODEL_REV, "dataset_rev": dataset_rev, "index_sha256": index_shas,
        "h_pool": feats["pool"], "y_pool": splits["pool"][1],
        "h_val": feats["validation"], "y_val": splits["validation"][1],
        "h_test": feats["held_out"], "y_test": splits["held_out"][1],
        "extract_seconds": time.perf_counter() - t0, "extract_cpu_seconds": time.process_time() - c0,
        "hashes": {k: _tensor_le_sha256(feats[k]) for k in ("pool", "validation", "held_out")},
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, feat_path)
    return payload


def _score_all(res_by_name: dict[str, dict]) -> dict:
    p1_hits, p2_hits, p3_rows = 0, 0, []
    for ds_name, res in res_by_name.items():
        for k in KS:
            c = res["cells"][str(k)]
            rm = c["random_summary"]["held_out_mean"]
            ld = c["logdet"]
            if ld["held_out_acc"] < rm - 0.02:
                p1_hits += 1
            if ld["D4_lev_ratio"] >= 1.5 or ld["D3_norm_ratio"] >= 1.2:
                p2_hits += 1
            for sel in ("logdet", "diversity"):
                d = c[sel]
                warn = (d["D3_norm_ratio"] >= 1.2) or (d["D4_lev_ratio"] >= 1.5)
                drop = d["held_out_acc"] < rm - 0.02
                p3_rows.append({
                    "dataset": ds_name, "k": k, "selector": sel,
                    "warn": warn, "drop_gt_2pp": drop,
                    "acc_minus_rand_pp": 100.0 * (d["held_out_acc"] - rm),
                    "hit": warn == drop,
                })
    return {
        "P1": {"hits": p1_hits, "total": len(res_by_name) * len(KS), "verdict": "HIT" if p1_hits >= 3 else "MISS"},
        "P2": {"hits": p2_hits, "total": len(res_by_name) * len(KS), "verdict": "HIT" if p2_hits >= 3 else "MISS"},
        "P3": {"hits": sum(r["hit"] for r in p3_rows), "total": len(p3_rows), "cells": p3_rows},
    }


def main() -> None:
    torch.set_num_threads(4)
    t_wall0, t_cpu0 = time.perf_counter(), time.process_time()
    lib_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    print(f"Loading {MODEL}@{MODEL_REV[:12]}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, cache_dir=str(DEFAULT_CACHE))
    model = AutoModel.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32, cache_dir=str(DEFAULT_CACHE))
    model.eval()
    results = {}
    extract_meta = {}
    for tag, rev, fn, ncls in (
        ("banking77", B77_REV, _load_b77_splits, B77_CLASSES),
        ("ledgar", LEDGAR_REV, _load_ledgar_splits, LEDGAR_CLASSES),
    ):
        if tag == "ledgar" and (time.perf_counter() - t_wall0) > 1500.0:
            extract_meta[tag] = {"status": "NOT_RUN", "reason": "exceeded time guard before LEDGAR"}
            continue
        data = _extract(tag, rev, fn, DEFAULT_CACHE, tok, model)
        extract_meta[tag] = {
            "status": "RUN",
            "extract_seconds": data["extract_seconds"],
            "extract_cpu_seconds": data["extract_cpu_seconds"],
            "index_sha256": data["index_sha256"],
            "feature_hashes": data["hashes"],
            "shape_pool": list(data["h_pool"].shape),
        }
        te0, ce0 = time.perf_counter(), time.process_time()
        res = _eval_dataset(tag, data, ncls)
        res["eval_seconds"] = time.perf_counter() - te0
        res["eval_cpu_seconds"] = time.process_time() - ce0
        results[tag] = res
        print(f"[{tag}] alpha={res['selected_alpha']} eval={res['eval_seconds']:.1f}s cpu={res['eval_cpu_seconds']:.1f}s", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "issue": 2305,
        "library_sha": lib_sha,
        "command": CMD,
        "environment": {
            "cpu": _cpu_model(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "threads": torch.get_num_threads(),
        },
        "model": {"name": MODEL, "revision": MODEL_REV, "license": MODEL_LICENSE, "pooling": "attention-mask mean", "max_seq_len": MAX_SEQ_LEN, "l2_norm": False},
        "datasets_meta": {
            "banking77": {"name": B77_DATASET, "revision": B77_REV, "license": B77_LICENSE, "num_classes": B77_CLASSES},
            "ledgar": {"name": LEDGAR_DATASET, "config": LEDGAR_CONFIG, "revision": LEDGAR_REV, "license": LEDGAR_LICENSE, "num_classes": LEDGAR_CLASSES},
        },
        "extraction": extract_meta,
        "total_wall_seconds": time.perf_counter() - t_wall0,
        "total_cpu_seconds": time.process_time() - t_cpu0,
        "datasets": results,
        "predictions": _score_all(results),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"DONE wall={out['total_wall_seconds']:.1f}s cpu={out['total_cpu_seconds']:.1f}s preds={out['predictions']}", flush=True)


if __name__ == "__main__":
    main()
