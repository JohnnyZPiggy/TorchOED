"""Phase S RQ1 / P14: class-quota logdet vs stratified random on BANKING77 and CLINC150 (#2027)."""
from __future__ import annotations

import json, platform, statistics, subprocess, sys, time
from pathlib import Path
import datasets, torch, torch.nn.functional as F, transformers

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.p14.cases import DATASET as B77_DATASET, DATASET_REV as B77_REV, MANIFEST, MODEL, MODEL_REV, SEED, freeze
from benchmarks.p14.rq1 import (
    CLINC_CONFIG, CLINC_DATASET, CLINC_LICENSE, CLINC_REV, KS, SEEDS,
    _extract_clinc150, _train_linear_probe,
)
from benchmarks.p14.run import DEFAULT_CACHE, EXPECTED_HASHES, SVD_DIM, _extract_features, _tensor_le_sha256
from torchoed.selection import select_subset_groups

CLINC_EXPECTED_HASHES = {
    "pool": "c24bfa5fd5838f2334427422d6ac74ccf14bcfcff16099e528d2d6351d8dc510",
    "validation": "1628413e990d35855e7eeb21716c3e948c99ac5e073f7b8730f5b54d6400013a",
    "held_out": "e8e955e6331416b512180894fadc9a33780e8bfd6bc86438c7e51bbaa3ced2f5",
}
DIAG_RESULTS = ROOT / "reports" / "s-rq1-diagnostics" / "results.json"
OUT_DIR = ROOT / "reports" / "s-rq1-stratified"


def _proportional_quotas(y_pool: torch.Tensor, num_classes: int, k: int) -> torch.Tensor:
    counts = torch.bincount(y_pool, minlength=num_classes).tolist()
    n = int(y_pool.numel())
    q = [(k * c) // n for c in counts]
    rem = k - sum(q)
    order = sorted(range(num_classes), key=lambda c: (-((k * counts[c]) % n), c))
    for c in order[:rem]:
        q[c] += 1
    assert sum(q) == k and all(0 <= q[c] <= counts[c] for c in range(num_classes))
    return torch.tensor(q, dtype=torch.long)


def _stratified_random(y_pool: torch.Tensor, quotas: torch.Tensor, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    parts = []
    for c, qc in enumerate(quotas.tolist()):
        if qc == 0:
            continue
        idx = (y_pool == c).nonzero(as_tuple=False).flatten()
        parts.append(idx[torch.randperm(int(idx.numel()), generator=gen)[:qc]])
    return torch.cat(parts, dim=0)


def _eval_dataset(name: str, data: dict, num_classes: int, ref_ds: dict) -> dict:
    h_pool, y_pool = data["h_pool"], data["y_pool"].to(torch.long)
    h_val, y_val = data["h_val"], data["y_val"].to(torch.long)
    h_test, y_test = data["h_test"], data["y_test"].to(torch.long)
    hashes = {sp: _tensor_le_sha256(data[dk]) for sp, dk in (("pool", "h_pool"), ("validation", "h_val"), ("held_out", "h_test"))}
    zp_raw = h_pool.to(torch.float64)
    mu, sd = zp_raw.mean(dim=0, keepdim=True), zp_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
    z_pool, z_val, z_test = (zp_raw - mu) / sd, (h_val.to(torch.float64) - mu) / sd, (h_test.to(torch.float64) - mu) / sd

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

    u = F.normalize(h_pool.to(torch.float64), p=2, dim=-1)
    uc = u - u.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(uc, full_matrices=False)
    X_svd = (uc @ Vh[:SVD_DIM].T).contiguous()
    alpha = float(ref_ds["selected_alpha"])

    cells = {}
    for k in KS:
        q_cover = torch.ones(num_classes, dtype=torch.long)
        q_prop = _proportional_quotas(y_pool, num_classes, k)
        ref_cell = ref_ds["cells"][str(k)]
        rand_mean = float(ref_cell["random_summary"]["held_out_mean"])
        rand_se = float(ref_cell["random_summary"]["held_out_se"])

        strat_runs = []
        for s in SEEDS:
            sub = _stratified_random(y_pool, q_prop, s)
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, alpha, num_classes)
            strat_runs.append({"seed": s, "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], **_diag(sub)})
        s_acc = [r["held_out_acc"] for r in strat_runs]
        s_mean = statistics.mean(s_acc)
        s_se = statistics.stdev(s_acc) / (len(s_acc) ** 0.5)
        s_diag = {dk: statistics.mean(r[dk] for r in strat_runs) for dk in ("D1_coverage", "D2_tv", "D3_norm_ratio", "D4_lev_ratio")}

        det = {}
        for mname, q_vec in (("logdet_cover", q_cover), ("logdet_prop", q_prop)):
            t_sel = time.perf_counter()
            sel = select_subset_groups(X_svd, k, groups=y_pool, quotas=q_vec, ridge=1.0)
            sel_s = time.perf_counter() - t_sel
            sub = sel["subset"].to(torch.long)
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, alpha, num_classes)
            det[mname] = {"held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"],
                          "select_seconds": sel_s, "relax_iter": 200, **_diag(sub)}

        z_cover_vs_rand = (det["logdet_cover"]["held_out_acc"] - rand_mean) / rand_se
        z_prop_vs_strat = (det["logdet_prop"]["held_out_acc"] - s_mean) / s_se
        preds = {
            "P2_hit": bool(det["logdet_prop"]["held_out_acc"] >= s_mean - 2.0 * s_se),
            "P3_hit": bool(det["logdet_prop"]["held_out_acc"] > s_mean + 2.0 * s_se),
        }
        if k == 2000:
            preds["P1_hit"] = bool(det["logdet_cover"]["held_out_acc"] < rand_mean - 2.0 * rand_se)
        cells[str(k)] = {
            "reference_from_2024": {
                "random_mean": rand_mean, "random_se": rand_se,
                "random_D1": ref_cell["random_summary"]["D1_coverage"], "random_D2": ref_cell["random_summary"]["D2_tv"],
                "logdet_acc": ref_cell["logdet"]["held_out_acc"],
                "logdet_D1": ref_cell["logdet"]["D1_coverage"], "logdet_D2": ref_cell["logdet"]["D2_tv"],
            },
            "strat_random_runs": strat_runs,
            "strat_random_summary": {"held_out_mean": s_mean, "held_out_se": s_se, **s_diag},
            "logdet_cover": {**det["logdet_cover"], "z_vs_random": z_cover_vs_rand},
            "logdet_prop": {**det["logdet_prop"], "z_vs_strat_random": z_prop_vs_strat},
            "predictions": preds,
        }
        print(f"[{name} k={k}] rand={rand_mean:.4f}+/-{rand_se:.4f} | strat_rand={s_mean:.4f}+/-{s_se:.4f} "
              f"| cover={det['logdet_cover']['held_out_acc']:.4f} (z={z_cover_vs_rand:+.2f}, {det['logdet_cover']['select_seconds']:.1f}s) "
              f"| prop={det['logdet_prop']['held_out_acc']:.4f} (z={z_prop_vs_strat:+.2f}, {det['logdet_prop']['select_seconds']:.1f}s)", flush=True)
    return {"num_classes": num_classes, "splits": {"pool": len(h_pool), "validation": len(h_val), "held_out": len(h_test)},
            "feature_hashes_sha256_f32le": hashes, "selected_alpha": alpha, "cells": cells}


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    diag = json.loads(DIAG_RESULTS.read_text(encoding="utf-8"))
    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if freeze(str(DEFAULT_CACHE)) != saved["protocol"]:
        raise RuntimeError("BANKING77 manifest mismatch")
    b77 = _extract_features(DEFAULT_CACHE)
    for sp, exp in EXPECTED_HASHES.items():
        act = _tensor_le_sha256(b77[{"pool": "h_pool", "validation": "h_val", "held_out": "h_test"}[sp]])
        if act != exp:
            raise RuntimeError(f"BANKING77 {sp} hash mismatch: {act} != {exp}")
    clinc = _extract_clinc150(DEFAULT_CACHE)
    for sp, exp in CLINC_EXPECTED_HASHES.items():
        act = _tensor_le_sha256(clinc[{"pool": "h_pool", "validation": "h_val", "held_out": "h_test"}[sp]])
        if act != exp:
            raise RuntimeError(f"CLINC150 {sp} hash mismatch: {act} != {exp}")

    res_b77 = _eval_dataset("banking77", b77, 77, diag["datasets"]["banking77"])
    res_clinc = _eval_dataset("clinc150", clinc, 150, diag["datasets"]["clinc150"])
    p1 = sum(int(ds["cells"]["2000"]["predictions"]["P1_hit"]) for ds in (res_b77, res_clinc))
    p2 = sum(int(ds["cells"][str(k)]["predictions"]["P2_hit"]) for ds in (res_b77, res_clinc) for k in KS)
    p3 = sum(int(ds["cells"][str(k)]["predictions"]["P3_hit"]) for ds in (res_b77, res_clinc) for k in KS)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    out = {
        "library_sha": sha, "argv": sys.argv, "wall_seconds": time.perf_counter() - t0,
        "reference_diagnostics_sha": diag["library_sha"],
        "environment": {"cpu": "AMD Ryzen 7 4800H", "processor": platform.processor(), "threads": 4,
                        "python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "datasets": datasets.__version__},
        "revisions": {"model": MODEL, "model_rev": MODEL_REV, "banking77": B77_DATASET, "banking77_rev": B77_REV,
                      "clinc150": CLINC_DATASET, "clinc150_config": CLINC_CONFIG, "clinc150_rev": CLINC_REV,
                      "clinc150_license": CLINC_LICENSE, "seeds": list(SEEDS), "split_seed": SEED},
        "prediction_hits": {"P1": f"{p1}/2", "P2": f"{p2}/4", "P3": f"{p3}/4"},
        "datasets": {"banking77": res_b77, "clinc150": res_clinc},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"DONE in {out['wall_seconds']:.1f}s | P1={p1}/2 P2={p2}/4 P3={p3}/4", flush=True)


if __name__ == "__main__":
    main()
