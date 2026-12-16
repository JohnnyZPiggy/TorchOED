"""Phase S RQ1: BANKING77 + CLINC150 gap reproduction and coverage/leverage diagnostics (#2013)."""
from __future__ import annotations

import json, os, platform, statistics, subprocess, sys, time
from pathlib import Path
import datasets, torch, torch.nn.functional as F, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.p14.cases import DATASET as B77_DATASET, DATASET_REV as B77_REV, MANIFEST, MODEL, MODEL_REV, SEED, freeze
from benchmarks.p14.run import (
    DEFAULT_CACHE, EXPECTED_HASHES, MAX_SEQ_LEN, SVD_DIM,
    _extract_features, _select_diversity, _tensor_le_sha256,
)
import torchoed

CLINC_DATASET = "clinc/clinc_oos"
CLINC_CONFIG = "plus"
CLINC_REV = "155b9c710419136e17307b80d0a13e68cd46b4ec"
CLINC_LICENSE = "CC BY 3.0 (cc-by-3.0)"
OUT_DIR = ROOT / "reports" / "s-rq1-diagnostics"
CMD = r"..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1.py"
SEEDS = (0, 1, 2, 3, 4)
KS = (500, 2000)
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1)


def _train_linear_probe(z_sub, y_sub, z_val, y_val, z_test, y_test, alpha: float, num_classes: int) -> dict[str, float]:
    """Body of benchmarks.p14.run._train_linear_probe generalised to num_classes."""
    t0 = time.perf_counter()
    W = torch.zeros((num_classes, z_sub.shape[1]), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((num_classes,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W, b], lr=1.0, max_iter=500, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-12,
    )
    def _closure():
        opt.zero_grad()
        loss = F.cross_entropy(z_sub @ W.T + b, y_sub) + 0.5 * alpha * W.square().sum()
        loss.backward()
        return loss
    opt.step(_closure)
    train_s = time.perf_counter() - t0
    with torch.inference_mode():
        val_acc = float((z_val @ W.T + b).argmax(dim=-1).eq(y_val).to(torch.float64).mean().item())
        test_acc = float("nan") if z_test is None else float(
            (z_test @ W.T + b).argmax(dim=-1).eq(y_test).to(torch.float64).mean().item()
        )
    return {"train_seconds": train_s, "val_acc": val_acc, "held_out_acc": test_acc}


def _extract_clinc150(cache_dir: Path, batch_size: int = 128) -> dict:
    feat_path = cache_dir / "smollm2_clinc150_features.pt"
    if feat_path.exists():
        cached = torch.load(feat_path, map_location="cpu", weights_only=False)
        if cached.get("model_rev") == MODEL_REV and cached.get("dataset_rev") == CLINC_REV:
            return cached
    ds = datasets.load_dataset(CLINC_DATASET, CLINC_CONFIG, revision=CLINC_REV, cache_dir=str(cache_dir))
    names = ds["train"].features["intent"].names
    oos_id = names.index("oos")
    def _in_scope(split_name: str):
        rows = [(t, l if l < oos_id else l - 1) for t, l in zip(ds[split_name]["text"], ds[split_name]["intent"]) if l != oos_id]
        return [r[0] for r in rows], torch.tensor([r[1] for r in rows], dtype=torch.long)
    tr_txt, tr_y = _in_scope("train")
    va_txt, va_y = _in_scope("validation")
    te_txt, te_y = _in_scope("test")
    val_idx = torch.randperm(len(va_txt), generator=torch.Generator().manual_seed(SEED))[:1000].sort().values.tolist()
    splits = {
        "pool": (tr_txt, tr_y),
        "validation": ([va_txt[i] for i in val_idx], va_y[val_idx]),
        "held_out": (te_txt, te_y),
    }
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, cache_dir=str(cache_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32, cache_dir=str(cache_dir))
    model.eval()
    t0, feats = time.perf_counter(), {}
    with torch.inference_mode():
        for name, (texts, _) in splits.items():
            chunks = []
            for start in range(0, len(texts), batch_size):
                enc = tok(texts[start : start + batch_size], truncation=True, max_length=MAX_SEQ_LEN, padding=True, return_tensors="pt")
                out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                lp = enc["attention_mask"].sum(dim=1) - 1
                chunks.append(out.last_hidden_state[torch.arange(len(lp)), lp].to(torch.float32).cpu())
            feats[name] = torch.cat(chunks, dim=0).contiguous()
            print(f"[clinc150] {name}: {tuple(feats[name].shape)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    payload = {
        "model_rev": MODEL_REV, "dataset_rev": CLINC_REV,
        "h_pool": feats["pool"], "y_pool": splits["pool"][1],
        "h_val": feats["validation"], "y_val": splits["validation"][1],
        "h_test": feats["held_out"], "y_test": splits["held_out"][1],
        "extract_seconds": time.perf_counter() - t0,
        "hashes": {k: _tensor_le_sha256(feats[k]) for k in ("pool", "validation", "held_out")},
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, feat_path)
    return payload


def _eval_dataset(name: str, data: dict, num_classes: int) -> dict:
    h_pool, y_pool = data["h_pool"], data["y_pool"]
    h_val, y_val = data["h_val"], data["y_val"]
    h_test, y_test = data["h_test"], data["y_test"]
    hashes = {sp: _tensor_le_sha256(data[dk]) for sp, dk in (("pool", "h_pool"), ("validation", "h_val"), ("held_out", "h_test"))}
    zp_raw = h_pool.to(torch.float64)
    mu, sd = zp_raw.mean(dim=0, keepdim=True), zp_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
    z_pool, z_val, z_test = (zp_raw - mu) / sd, (h_val.to(torch.float64) - mu) / sd, (h_test.to(torch.float64) - mu) / sd

    # Diagnostics precomputations on pool only
    p_pool = torch.bincount(y_pool, minlength=num_classes).to(torch.float64) / len(y_pool)
    norms = z_pool.norm(dim=-1)
    norm_mean = float(norms.mean())
    L = torch.linalg.cholesky(z_pool.T @ z_pool + 1e-6 * torch.eye(z_pool.shape[1], dtype=torch.float64))
    lev = torch.linalg.solve_triangular(L, z_pool.T, upper=False).square().sum(dim=0)
    lev_mean = float(lev.mean())

    def _diag(sub: torch.Tensor) -> dict[str, float]:
        ys = y_pool[sub]
        p_sub = torch.bincount(ys, minlength=num_classes).to(torch.float64) / len(ys)
        return {
            "D1_coverage": float((p_sub > 0).sum().item()) / num_classes,
            "D2_tv": float(0.5 * (p_sub - p_pool).abs().sum().item()),
            "D3_norm_ratio": float(norms[sub].mean().item()) / norm_mean,
            "D4_lev_ratio": float(lev[sub].mean().item()) / lev_mean,
        }

    # SVD for logdet selector (exact v1/v2 construction)
    u = F.normalize(h_pool.to(torch.float64), p=2, dim=-1)
    uc = u - u.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(uc, full_matrices=False)
    X_svd = (uc @ Vh[:SVD_DIM].T).contiguous()

    # Tune alpha on validation (random k=2000 seed 0; ties -> larger alpha)
    tune_sub = torch.randperm(len(h_pool), generator=torch.Generator().manual_seed(0))[:2000]
    alpha_table, best_alpha, best_val = [], ALPHAS[0], -1.0
    for a in ALPHAS:
        tr = _train_linear_probe(z_pool[tune_sub], y_pool[tune_sub], z_val, y_val, None, None, a, num_classes)
        alpha_table.append({"alpha": a, "val_acc": tr["val_acc"], "train_seconds": tr["train_seconds"]})
        if tr["val_acc"] >= best_val:
            best_val, best_alpha = tr["val_acc"], a
    print(f"[{name}] selected alpha={best_alpha:g} (val={best_val:.4f})", flush=True)

    cells = {}
    for k in KS:
        rand_runs = []
        for s in SEEDS:
            sub = torch.randperm(len(h_pool), generator=torch.Generator().manual_seed(s))[:k]
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, best_alpha, num_classes)
            rand_runs.append({"seed": s, "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], **_diag(sub)})
        det = {}
        for mname, sub in (
            ("logdet", torchoed.select_subset(X_svd, k, ridge=1.0, criterion="D")["subset"].to(torch.long)),
            ("diversity", _select_diversity(h_pool, k)),
        ):
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, best_alpha, num_classes)
            det[mname] = {"held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], **_diag(sub)}
        r_acc = [r["held_out_acc"] for r in rand_runs]
        r_mean, r_se = statistics.mean(r_acc), statistics.stdev(r_acc) / (len(r_acc) ** 0.5)
        r_diag = {dk: statistics.mean(r[dk] for r in rand_runs) for dk in ("D1_coverage", "D2_tv", "D3_norm_ratio", "D4_lev_ratio")}
        pred_neg = det["logdet"]["D1_coverage"] < r_diag["D1_coverage"]
        obs_neg = (det["logdet"]["held_out_acc"] - r_mean) < 0.0
        cells[str(k)] = {
            "random_runs": rand_runs,
            "random_summary": {"held_out_mean": r_mean, "held_out_se": r_se, **r_diag},
            "logdet": det["logdet"], "diversity": det["diversity"],
            "prediction": {"predicted_sign": "-" if pred_neg else "+", "observed_sign": "-" if obs_neg else "+",
                           "hit": bool(pred_neg == obs_neg), "gap_logdet_minus_random": det["logdet"]["held_out_acc"] - r_mean},
        }
        print(f"[{name} k={k}] rand={r_mean:.4f}+/-{r_se:.4f} (D1={r_diag['D1_coverage']:.3f}) "
              f"logdet={det['logdet']['held_out_acc']:.4f} (D1={det['logdet']['D1_coverage']:.3f}, D3={det['logdet']['D3_norm_ratio']:.2f}, D4={det['logdet']['D4_lev_ratio']:.2f}) "
              f"div={det['diversity']['held_out_acc']:.4f} (D1={det['diversity']['D1_coverage']:.3f})", flush=True)
    return {"num_classes": num_classes, "splits": {"pool": len(h_pool), "validation": len(h_val), "held_out": len(h_test)},
            "feature_hashes_sha256_f32le": hashes, "alpha_tuning": alpha_table, "selected_alpha": best_alpha, "cells": cells}


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if freeze(str(DEFAULT_CACHE)) != saved["protocol"]:
        raise RuntimeError("BANKING77 manifest mismatch")
    b77 = _extract_features(DEFAULT_CACHE)
    for sp, exp in EXPECTED_HASHES.items():
        act = _tensor_le_sha256(b77[{"pool": "h_pool", "validation": "h_val", "held_out": "h_test"}[sp]])
        if act != exp:
            raise RuntimeError(f"BANKING77 {sp} hash mismatch: {act} != {exp}")
    clinc = _extract_clinc150(DEFAULT_CACHE)
    res_b77 = _eval_dataset("banking77", b77, 77)
    res_clinc = _eval_dataset("clinc150", clinc, 150)
    hits = sum(int(ds["cells"][str(k)]["prediction"]["hit"]) for ds in (res_b77, res_clinc) for k in KS)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    out = {
        "library_sha": sha, "command": CMD, "wall_seconds": time.perf_counter() - t0,
        "environment": {"cpu": "AMD Ryzen 7 4800H", "processor": platform.processor(), "threads": 4,
                        "python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "datasets": datasets.__version__},
        "revisions": {"model": MODEL, "model_rev": MODEL_REV, "banking77": B77_DATASET, "banking77_rev": B77_REV,
                      "clinc150": CLINC_DATASET, "clinc150_config": CLINC_CONFIG, "clinc150_rev": CLINC_REV,
                      "clinc150_license": CLINC_LICENSE, "seeds": list(SEEDS), "split_seed": SEED},
        "prediction_hits": f"{hits}/4",
        "datasets": {"banking77": res_b77, "clinc150": res_clinc},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"DONE in {out['wall_seconds']:.1f}s | hits={hits}/4", flush=True)


if __name__ == "__main__":
    main()
