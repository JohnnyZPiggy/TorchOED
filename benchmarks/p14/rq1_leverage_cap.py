"""Phase S RQ1: leverage-capped logdet selection across 4 datasets (#2297)."""
from __future__ import annotations

import json, platform, statistics, subprocess, sys, time
from pathlib import Path

import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.p14.cases import MANIFEST, MODEL, MODEL_REV, SEED, freeze
from benchmarks.p14.rq1 import ALPHAS, CLINC_REV, KS, SEEDS, _extract_clinc150, _train_linear_probe
from benchmarks.p14.rq1_prospective import DBP_REV, EXPECTED_INDEX_SHA as DBP_INDEX_SHA, _cpu_model, _extract_dbpedia14
from benchmarks.p14.rq1_prospective_3 import EXPECTED_INDEX_SHA as LED_INDEX_SHA, REV as LED_REV, _extract_ledgar
from benchmarks.p14.run import (
    DEFAULT_CACHE, EXPECTED_HASHES as B77_HASHES, SVD_DIM,
    _extract_features, _select_diversity, _tensor_le_sha256,
)
import torchoed

OUT_DIR = ROOT / "reports" / "s-rq1-leverage-cap"
REF_DIAG = ROOT / "reports" / "s-rq1-diagnostics" / "results.json"
REF_DBP = ROOT / "reports" / "s-rq1-prospective" / "results.json"
REF_LED = ROOT / "reports" / "s-rq1-prospective-3" / "results.json"
CMD = r"..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_leverage_cap.py"
LABELS = {"banking77": "BANKING77", "clinc150": "CLINC150", "dbpedia14": "DBpedia-14", "ledgar": "LEDGAR"}
CAP_Q = 0.9


def _eval_with_cap(name: str, data: dict, num_classes: int, ref: dict) -> dict:
    # Adapted from rq1_normalized._eval_with_unit (lines 34-119) to add logdet_cap selector.
    h_pool, y_pool = data["h_pool"], data["y_pool"]
    h_val, y_val = data["h_val"], data["y_val"]
    h_test, y_test = data["h_test"], data["y_test"]
    hashes = {sp: _tensor_le_sha256(data[dk]) for sp, dk in (("pool", "h_pool"), ("validation", "h_val"), ("held_out", "h_test"))}
    if hashes != ref["feature_hashes_sha256_f32le"]:
        raise RuntimeError(f"{name} cached feature hashes do not match committed reference")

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
    Lx = torch.linalg.cholesky(X_svd.T @ X_svd + 1e-6 * torch.eye(X_svd.shape[1], dtype=torch.float64))
    lev_x = torch.linalg.solve_triangular(Lx, X_svd.T, upper=False).square().sum(dim=0)
    q_thr = float(torch.quantile(lev_x, CAP_Q).item())
    keep = torch.nonzero(lev_x <= q_thr, as_tuple=False).flatten()

    tune_sub = torch.randperm(len(h_pool), generator=torch.Generator().manual_seed(0))[:2000]
    best_alpha, best_val = ALPHAS[0], -1.0
    for a in ALPHAS:
        tr = _train_linear_probe(z_pool[tune_sub], y_pool[tune_sub], z_val, y_val, None, None, a, num_classes)
        if tr["val_acc"] >= best_val:
            best_val, best_alpha = tr["val_acc"], a

    cells, max_repro_diff = {}, 0.0
    for k in KS:
        rand_runs = []
        for s in SEEDS:
            sub = torch.randperm(len(h_pool), generator=torch.Generator().manual_seed(s))[:k]
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, best_alpha, num_classes)
            rand_runs.append({"seed": s, "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], **_diag(sub)})
        sub_cap = keep[torchoed.select_subset(X_svd[keep], k, ridge=1.0, criterion="D")["subset"].to(torch.long)]
        det = {}
        for mname, sub in (
            ("logdet", torchoed.select_subset(X_svd, k, ridge=1.0, criterion="D")["subset"].to(torch.long)),
            ("logdet_cap", sub_cap),
            ("diversity", _select_diversity(h_pool, k)),
        ):
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, best_alpha, num_classes)
            det[mname] = {"held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], **_diag(sub)}
        r_acc = [r["held_out_acc"] for r in rand_runs]
        r_mean, r_se = statistics.mean(r_acc), statistics.stdev(r_acc) / (len(r_acc) ** 0.5)
        r_diag = {dk: statistics.mean(r[dk] for r in rand_runs) for dk in ("D1_coverage", "D2_tv", "D3_norm_ratio", "D4_lev_ratio")}
        ref_cell = ref["cells"][str(k)]
        repro_diff = max(
            abs(r_mean - ref_cell["random_summary"]["held_out_mean"]),
            abs(det["logdet"]["held_out_acc"] - ref_cell["logdet"]["held_out_acc"]),
            abs(det["diversity"]["held_out_acc"] - ref_cell["diversity"]["held_out_acc"]),
        )
        max_repro_diff = max(max_repro_diff, repro_diff)
        cells[str(k)] = {
            "random_summary": {"held_out_mean": r_mean, "held_out_se": r_se, **r_diag},
            "logdet": det["logdet"], "logdet_cap": det["logdet_cap"], "diversity": det["diversity"],
            "repro_diff_vs_ref": repro_diff,
        }
        print(
            f"[{name} k={k}] rand={r_mean:.4f} logdet={det['logdet']['held_out_acc']:.4f} "
            f"cap={det['logdet_cap']['held_out_acc']:.4f} (D4={det['logdet_cap']['D4_lev_ratio']:.2f} vs {det['logdet']['D4_lev_ratio']:.2f}) "
            f"div={det['diversity']['held_out_acc']:.4f} diff={repro_diff:.2e}", flush=True,
        )
    return {
        "num_classes": num_classes, "selected_alpha": best_alpha, "cap_quantile": CAP_Q,
        "cap_threshold_svd_lev": q_thr, "kept_rows": int(keep.numel()), "pool_rows": int(len(h_pool)),
        "feature_hashes_sha256_f32le": hashes, "max_repro_diff": max_repro_diff, "cells": cells,
    }


def _score(datasets_out: dict) -> dict:
    p1, p2, p3 = {}, {}, {}
    for ds_key, ds_val in datasets_out.items():
        for k in KS:
            c = ds_val["cells"][str(k)]
            key = f"{ds_key}_k{k}"
            p1[key] = bool(c["logdet_cap"]["held_out_acc"] >= c["random_summary"]["held_out_mean"] - 0.02)
            p2[key] = bool(c["logdet_cap"]["held_out_acc"] > c["logdet"]["held_out_acc"])
            p3[key] = bool(c["logdet_cap"]["D4_lev_ratio"] < c["logdet"]["D4_lev_ratio"])
    return {
        "P1": {"verdict": "HIT" if sum(p1.values()) >= 5 else "MISS", "count": sum(p1.values()), "cells": p1},
        "P2": {"verdict": "HIT" if all(p2.values()) else "MISS", "count": sum(p2.values()), "cells": p2},
        "P3": {"verdict": "HIT" if all(p3.values()) else "MISS", "count": sum(p3.values()), "cells": p3},
    }


def _write_summary(out: dict) -> None:
    env, preds = out["environment"], out["predictions"]
    lines = [
        "# Phase S RQ1 — Leverage-Capped `logdet_cap` vs Raw `logdet` on 4 Datasets (#2297)", "",
        f"Library `{out['library_sha'][:12]}`; {env['cpu']} ({env['threads']} threads), Python {env['python']}, "
        f"torch {env['torch']}; wall {out['wall_seconds']:.1f} s / CPU {out['cpu_seconds']:.1f} s; `{out['command']}`.",
        f"Model `{MODEL}@{MODEL_REV[:12]}`; cached features only (no new extraction); fixed 10 % leverage cap (`q = {CAP_Q}`, not tuned): "
        "drop top 10 % of pool rows by leverage on `X_svd`, then run unchanged `torchoed.select_subset(..., k, ridge=1.0, criterion=\"D\")`. "
        "Probe training and D1–D4 use raw standardized features `z_pool`.", "",
    ]
    for ds_key in ("banking77", "clinc150", "dbpedia14", "ledgar"):
        ds = out["datasets"][ds_key]
        lines += [
            f"## {LABELS[ds_key]} (`alpha = {ds['selected_alpha']:g}`, kept {ds['kept_rows']}/{ds['pool_rows']}, max repro diff `{ds['max_repro_diff']:.2e}`)", "",
            "| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k in KS:
            c = ds["cells"][str(k)]
            rs = c["random_summary"]
            lines.append(
                f"| random (5 seeds) | {k} | {rs['held_out_mean']:.4f} ± {rs['held_out_se']:.4f} | "
                f"{rs['D1_coverage']:.3f} | {rs['D2_tv']:.3f} | {rs['D3_norm_ratio']:.2f} | {rs['D4_lev_ratio']:.2f} |"
            )
            for sel in ("logdet", "logdet_cap", "diversity"):
                d = c[sel]
                lines.append(
                    f"| {sel} | {k} | {d['held_out_acc']:.4f} | "
                    f"{d['D1_coverage']:.3f} | {d['D2_tv']:.3f} | {d['D3_norm_ratio']:.2f} | {d['D4_lev_ratio']:.2f} |"
                )
        lines.append("")
    lines += [
        "## Pre-registered predictions (`PREDICTIONS.md`)", "",
        f"- **P1** (≥ 5/8 cells `logdet_cap ≥ random mean − 2 pp`): **{preds['P1']['verdict']}** ({preds['P1']['count']}/8).",
        f"- **P2** (8/8 cells `logdet_cap > logdet`): **{preds['P2']['verdict']}** ({preds['P2']['count']}/8).",
        f"- **P3** (8/8 cells `logdet_cap` D4 < `logdet` D4): **{preds['P3']['verdict']}** ({preds['P3']['count']}/8).", "",
        "All diagnostic–accuracy relationships reported here are observational and **associated with** selection behaviour on this single frozen backbone.", "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    torch.set_num_threads(4)
    t0, cpu0 = time.perf_counter(), time.process_time()
    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if freeze(str(DEFAULT_CACHE)) != saved["protocol"]:
        raise RuntimeError("BANKING77 manifest mismatch")
    b77 = _extract_features(DEFAULT_CACHE)
    for sp, exp in B77_HASHES.items():
        if _tensor_le_sha256(b77[{"pool": "h_pool", "validation": "h_val", "held_out": "h_test"}[sp]]) != exp:
            raise RuntimeError(f"BANKING77 {sp} hash mismatch")
    ref_diag, ref_dbp, ref_led = (json.loads(p.read_text(encoding="utf-8")) for p in (REF_DIAG, REF_DBP, REF_LED))
    datasets_out = {
        "banking77": _eval_with_cap("banking77", b77, 77, ref_diag["datasets"]["banking77"]),
        "clinc150": _eval_with_cap("clinc150", _extract_clinc150(DEFAULT_CACHE), 150, ref_diag["datasets"]["clinc150"]),
        "dbpedia14": _eval_with_cap("dbpedia14", _extract_dbpedia14(DEFAULT_CACHE), 14, ref_dbp["datasets"]["dbpedia14"]),
        "ledgar": _eval_with_cap("ledgar", _extract_ledgar(DEFAULT_CACHE), 100, ref_led["datasets"]["ledgar"]),
    }
    preds = _score(datasets_out)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    out = {
        "library_sha": sha, "command": CMD, "cap_quantile": CAP_Q,
        "wall_seconds": time.perf_counter() - t0, "cpu_seconds": time.process_time() - cpu0,
        "environment": {"cpu": _cpu_model(), "processor": platform.processor(), "threads": torch.get_num_threads(),
                        "python": platform.python_version(), "torch": torch.__version__},
        "revisions": {"model": MODEL, "model_rev": MODEL_REV, "clinc150_rev": CLINC_REV, "dbpedia14_rev": DBP_REV,
                      "dbpedia14_index_sha256": DBP_INDEX_SHA, "ledgar_rev": LED_REV, "ledgar_index_sha256": LED_INDEX_SHA,
                      "seeds": list(SEEDS), "split_seed": SEED},
        "predictions": preds, "datasets": datasets_out,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    _write_summary(out)
    print(f"DONE in {out['wall_seconds']:.1f}s (cpu {out['cpu_seconds']:.1f}s) | P1={preds['P1']['verdict']} P2={preds['P2']['verdict']} P3={preds['P3']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
