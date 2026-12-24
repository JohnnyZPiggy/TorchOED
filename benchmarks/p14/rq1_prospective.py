"""Phase S RQ1 prospective pre-registered test on DBpedia-14 (#2258)."""
from __future__ import annotations

import json, platform, subprocess, sys, time
from pathlib import Path

import datasets, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.p14.cases import MODEL, MODEL_REV, SEED, index_record
from benchmarks.p14.rq1 import KS, SEEDS, _eval_dataset
from benchmarks.p14.run import DEFAULT_CACHE, MAX_SEQ_LEN, _tensor_le_sha256

DBP_DATASET = "fancyzhx/dbpedia_14"
DBP_CONFIG = "dbpedia_14"
DBP_REV = "9abd46cf7fc8b4c64290f26993c540b92aa145ac"
DBP_LICENSE = "cc-by-sa-3.0"
NUM_CLASSES = 14
EXPECTED_INDEX_SHA = {
    "pool": "5fab016130b9c4f272f2c4fd06df5bf5e975c5391430fe98d5c782bddfad4e6d",
    "validation": "9fe7726ea5754bee1a4513d011f9a37bf039e8a06a875c338661c6f6f97205c3",
    "held_out": "8af87a4e9ee72ec23fefa854cd8dae840d513571fcd938fe372970ae595f3d2a",
}
OUT_DIR = ROOT / "reports" / "s-rq1-prospective"
CMD = r"..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_prospective.py"


def _cpu_model() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or "unknown"


def _fmt_text(title: str, content: str) -> str:
    t = title.strip()
    return f"{t}\n{content}" if t else content


def _extract_dbpedia14(cache_dir: Path, batch_size: int = 128) -> dict:
    feat_path = cache_dir / "smollm2_dbpedia14_features.pt"
    if feat_path.exists():
        cached = torch.load(feat_path, map_location="cpu", weights_only=False)
        if cached.get("model_rev") == MODEL_REV and cached.get("dataset_rev") == DBP_REV:
            return cached

    ds = datasets.load_dataset(DBP_DATASET, DBP_CONFIG, revision=DBP_REV, cache_dir=str(cache_dir))
    pool_t = torch.randperm(len(ds["train"]), generator=torch.Generator().manual_seed(SEED))[:15000]
    ptest = torch.randperm(len(ds["test"]), generator=torch.Generator().manual_seed(SEED))
    val_t, test_t = ptest[:1000], ptest[1000:5500]
    for name, idx_t in (("pool", pool_t), ("validation", val_t), ("held_out", test_t)):
        rec = index_record(idx_t)
        if rec["sha256"] != EXPECTED_INDEX_SHA[name]:
            raise RuntimeError(f"DBpedia-14 {name} index hash mismatch: {rec['sha256']}")

    def _rows(split_name: str, idx_t: torch.Tensor):
        idx = idx_t.sort().values.tolist()
        sub = ds[split_name].select(idx)
        texts = [_fmt_text(t, c) for t, c in zip(sub["title"], sub["content"])]
        labels = torch.tensor(sub["label"], dtype=torch.long)
        return texts, labels

    splits = {
        "pool": _rows("train", pool_t),
        "validation": _rows("test", val_t),
        "held_out": _rows("test", test_t),
    }

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, cache_dir=str(cache_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, dtype=torch.float32, cache_dir=str(cache_dir)
    )
    model.eval()
    t0, cpu0, feats = time.perf_counter(), time.process_time(), {}
    with torch.inference_mode():
        for name, (texts, _) in splits.items():
            chunks = []
            for start in range(0, len(texts), batch_size):
                enc = tok(
                    texts[start : start + batch_size],
                    truncation=True,
                    max_length=MAX_SEQ_LEN,
                    padding=True,
                    return_tensors="pt",
                )
                out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                lp = enc["attention_mask"].sum(dim=1) - 1
                chunks.append(out.last_hidden_state[torch.arange(len(lp)), lp].to(torch.float32).cpu())
            feats[name] = torch.cat(chunks, dim=0).contiguous()
            print(f"[dbpedia14] {name}: {tuple(feats[name].shape)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    payload = {
        "model_rev": MODEL_REV,
        "dataset_rev": DBP_REV,
        "h_pool": feats["pool"],
        "y_pool": splits["pool"][1],
        "h_val": feats["validation"],
        "y_val": splits["validation"][1],
        "h_test": feats["held_out"],
        "y_test": splits["held_out"][1],
        "extract_seconds": time.perf_counter() - t0,
        "extract_cpu_seconds": time.process_time() - cpu0,
        "hashes": {k: _tensor_le_sha256(feats[k]) for k in ("pool", "validation", "held_out")},
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, feat_path)
    return payload


def _score_predictions(res: dict) -> dict:
    cells = res["cells"]
    p1_checks = {
        str(k): bool(cells[str(k)]["logdet"]["held_out_acc"] < cells[str(k)]["random_summary"]["held_out_mean"])
        for k in KS
    }
    p2_checks = {
        str(k): bool(
            cells[str(k)]["logdet"]["D4_lev_ratio"] >= 1.5
            and cells[str(k)]["logdet"]["D3_norm_ratio"] >= 1.2
        )
        for k in KS
    }
    p3_cells = {}
    for k in KS:
        r_mean = cells[str(k)]["random_summary"]["held_out_mean"]
        for sel in ("logdet", "diversity"):
            d = cells[str(k)][sel]
            warn = bool(d["D3_norm_ratio"] >= 1.2 or d["D4_lev_ratio"] >= 1.5)
            drop = bool(d["held_out_acc"] < r_mean - 0.02)
            p3_cells[f"{sel}_k{k}"] = {
                "warn": warn,
                "drop_gt_2pp": drop,
                "gap_pp": 100.0 * (d["held_out_acc"] - r_mean),
                "hit": bool(warn == drop),
            }
    p3_hits = sum(int(v["hit"]) for v in p3_cells.values())
    return {
        "P1": {"verdict": "HIT" if all(p1_checks.values()) else "MISS", "by_k": p1_checks},
        "P2": {"verdict": "HIT" if all(p2_checks.values()) else "MISS", "by_k": p2_checks},
        "P3": {"verdict": f"{p3_hits}/4", "hits": p3_hits, "cells": p3_cells},
    }


def _write_summary(out: dict) -> None:
    env = out["environment"]
    res = out["datasets"]["dbpedia14"]
    preds = out["predictions"]
    lines = [
        "# Phase S RQ1 — Prospective Pre-Registered Test on DBpedia-14 (#2258)",
        "",
        f"Library `{out['library_sha'][:12]}`; {env['cpu']} ({env['threads']} threads), Python {env['python']}, "
        f"torch {env['torch']}, transformers {env['transformers']}, datasets {env['datasets']}; "
        f"wall {out['wall_seconds']:.1f} s / CPU {out['eval_cpu_seconds']:.1f} s "
        f"(feature extraction wall {out['extract_seconds']:.1f} s"
        + (f" / CPU {out['extract_cpu_seconds']:.1f} s" if out.get("extract_cpu_seconds") is not None else ", CPU not recorded in initial cache")
        + f"); `{out['command']}`.",
        f"Model `{MODEL}@{MODEL_REV[:12]}`; DBpedia-14 `{DBP_DATASET}@{DBP_REV[:12]}` "
        f"(card license `{DBP_LICENSE}`, 14 topic classes, pool 15 000 / val 1 000 / test 4 500; "
        f"split seed {SEED}; index hashes `{EXPECTED_INDEX_SHA['pool'][:8]}` / "
        f"`{EXPECTED_INDEX_SHA['validation'][:8]}` / `{EXPECTED_INDEX_SHA['held_out'][:8]}`). "
        f"Selected `alpha = {res['selected_alpha']:g}` (top edge of pre-registered grid).",
        "",
        "| Dataset | k | Selector | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for k in KS:
        c = res["cells"][str(k)]
        rs = c["random_summary"]
        lines.append(
            f"| DBpedia-14 | {k} | random (5 seeds) | {rs['held_out_mean']:.4f} ± {rs['held_out_se']:.4f} | "
            f"{rs['D1_coverage']:.3f} | {rs['D2_tv']:.3f} | {rs['D3_norm_ratio']:.2f} | {rs['D4_lev_ratio']:.2f} |"
        )
        for sel in ("logdet", "diversity"):
            d = c[sel]
            lines.append(
                f"| DBpedia-14 | {k} | {sel} | {d['held_out_acc']:.4f} | "
                f"{d['D1_coverage']:.3f} | {d['D2_tv']:.3f} | {d['D3_norm_ratio']:.2f} | {d['D4_lev_ratio']:.2f} |"
            )
    lines += [
        "",
        "## Pre-registered predictions (`PREDICTIONS.md`)",
        "",
        f"- **P1:** **{preds['P1']['verdict']}** (`logdet` < `random` mean at k=500: {preds['P1']['by_k']['500']}, k=2000: {preds['P1']['by_k']['2000']}).",
        f"- **P2:** **{preds['P2']['verdict']}** (`D4 >= 1.5` and `D3 >= 1.2` for `logdet` at k=500: {preds['P2']['by_k']['500']}, k=2000: {preds['P2']['by_k']['2000']}).",
        f"- **P3 (warning rule):** **{preds['P3']['verdict']}** hits.",
    ]
    for key, val in preds["P3"]["cells"].items():
        status = "HIT" if val["hit"] else "MISS"
        lines.append(
            f"  - `{key}`: warn={val['warn']}, acc-rand={val['gap_pp']:+.2f} pp (drop>2pp={val['drop_gt_2pp']}) → **{status}**"
        )
    lines += [
        "",
        "All diagnostic–accuracy relationships reported here are observational and **associated with** selection behaviour on this single frozen backbone and dataset.",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    torch.set_num_threads(4)
    threads = torch.get_num_threads()
    t0 = time.perf_counter()
    dbp = _extract_dbpedia14(DEFAULT_CACHE)
    eval_t0, eval_cpu0 = time.perf_counter(), time.process_time()
    res = _eval_dataset("dbpedia14", dbp, NUM_CLASSES)
    eval_wall = time.perf_counter() - eval_t0
    eval_cpu = time.process_time() - eval_cpu0
    preds = _score_predictions(res)
    for cell in res["cells"].values():
        if "prediction" in cell:
            cell["legacy_d1_rule_2013"] = cell.pop("prediction")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    out = {
        "library_sha": sha,
        "command": CMD,
        "wall_seconds": time.perf_counter() - t0,
        "eval_wall_seconds": eval_wall,
        "eval_cpu_seconds": eval_cpu,
        "extract_seconds": float(dbp["extract_seconds"]),
        "extract_cpu_seconds": float(dbp["extract_cpu_seconds"]) if "extract_cpu_seconds" in dbp else None,
        "environment": {
            "cpu": _cpu_model(),
            "processor": platform.processor(),
            "threads": threads,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
        },
        "revisions": {
            "model": MODEL,
            "model_rev": MODEL_REV,
            "dataset": DBP_DATASET,
            "dataset_config": DBP_CONFIG,
            "dataset_rev": DBP_REV,
            "dataset_license": DBP_LICENSE,
            "seeds": list(SEEDS),
            "split_seed": SEED,
            "index_sha256": EXPECTED_INDEX_SHA,
        },
        "predictions": preds,
        "datasets": {"dbpedia14": res},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    _write_summary(out)
    print(f"DONE in {out['wall_seconds']:.1f}s | P1={preds['P1']['verdict']} P2={preds['P2']['verdict']} P3={preds['P3']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
