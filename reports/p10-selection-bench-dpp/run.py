"""Ridge k-DPP columns (MAP and sampling) on the frozen P10 data-selection benchmark (Issue #1604)."""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

import torch

from torchoed.selection import dpp_batch

OUT_DIR = Path(__file__).resolve().parent
PRIOR_RESULTS_PATH = OUT_DIR.parent / "p10-selection-bench" / "results.json"

# Copied unchanged from reports/p10-selection-bench/run.py (PR #1550):
# INSTANCES, _draw_rows, _make_instance, _eval_metrics, _mean_std.
INSTANCES = (
    {"id": "S1", "seed": 1101, "m": 20_000, "d": 16, "k": 32, "ridge": 1.0, "dist": "N(0, I_d)"},
    {"id": "S2", "seed": 1102, "m": 20_000, "d": 32, "k": 64, "ridge": 1.0, "dist": "20-component Gaussian mixture"},
    {"id": "S3", "seed": 1103, "m": 50_000, "d": 64, "k": 128, "ridge": 0.1, "dist": "rank-8 + 0.05 N(0, I_64)"},
    {"id": "S4", "seed": 1104, "m": 20_000, "d": 16, "k": 16, "ridge": 1.0, "dist": "heavy-tail t_3"},
)


def _draw_rows(inst_id: str, n: int, d: int, gen: torch.Generator, fixed: dict[str, torch.Tensor]) -> torch.Tensor:
    if inst_id == "S1":
        return torch.randn((n, d), generator=gen, dtype=torch.float64)
    if inst_id == "S2":
        labels = torch.multinomial(fixed["prob"], n, replacement=True, generator=gen)
        return fixed["centres"][labels] + torch.randn((n, d), generator=gen, dtype=torch.float64)
    if inst_id == "S3":
        z = torch.randn((n, 8), generator=gen, dtype=torch.float64)
        e = torch.randn((n, 64), generator=gen, dtype=torch.float64)
        return z @ fixed["A"] + 0.05 * e
    if inst_id == "S4":
        g = torch.randn((n, 16), generator=gen, dtype=torch.float64)
        c = torch.randn((n, 3), generator=gen, dtype=torch.float64).pow(2).sum(dim=1)
        return g / (c / 3.0).sqrt().unsqueeze(1)
    raise ValueError(f"unknown instance {inst_id}")


def _make_instance(cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(cfg["seed"])
    m, d = cfg["m"], cfg["d"]
    fixed: dict[str, torch.Tensor] = {}
    if cfg["id"] == "S2":
        fixed["centres"] = 3.0 * torch.randn((20, d), generator=gen, dtype=torch.float64)
        prob = torch.arange(1, 21, dtype=torch.float64).pow(-1.2)
        fixed["prob"] = prob / prob.sum()
    elif cfg["id"] == "S3":
        fixed["A"] = torch.randn((8, 64), generator=gen, dtype=torch.float64)
    X = _draw_rows(cfg["id"], m, d, gen, fixed)
    beta = torch.randn((d,), generator=gen, dtype=torch.float64) / math.sqrt(d)
    eps = 0.5 * torch.randn((m,), generator=gen, dtype=torch.float64)
    X_test = _draw_rows(cfg["id"], 5000, d, gen, fixed)
    eps_test = 0.5 * torch.randn((5000,), generator=gen, dtype=torch.float64)
    return X, X @ beta + eps, X_test, X_test @ beta + eps_test


def _eval_metrics(
    X: torch.Tensor,
    y: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    subset: torch.Tensor,
    ridge: float,
) -> dict[str, float]:
    d = X.shape[1]
    Xs, ys = X[subset], y[subset]
    M = ridge * torch.eye(d, dtype=torch.float64) + Xs.T @ Xs
    psi = float(torch.linalg.slogdet(M).logabsdet.item() - d * math.log(ridge))
    beta_hat = torch.linalg.solve(M, Xs.T @ ys)
    mse = float((X_test @ beta_hat - y_test).pow(2).mean().item())
    return {"psi": psi, "test_mse": mse, "excess_risk": mse - 0.25}


def _mean_std(vals: list[float]) -> tuple[float, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    return float(t.mean().item()), float(t.std(unbiased=True).item())


def _run_instance(cfg: dict, prior_methods: dict) -> dict:
    X, y, X_test, y_test = _make_instance(cfg)
    k, ridge = cfg["k"], cfg["ridge"]
    rec: dict = {"config": cfg, "methods": {}}

    # 1. DPP-MAP: dpp_batch(X, k, mode="map", ridge=lambda)
    try:
        t0 = time.perf_counter()
        res = dpp_batch(X, k, mode="map", ridge=ridge)
        dt = time.perf_counter() - t0
        met = _eval_metrics(X, y, X_test, y_test, res["indices"], ridge)
        rec["methods"]["dpp_map"] = {
            "status": "OK",
            **met,
            "log_det": float(res["log_det"]),
            "log_upper": float(res["log_upper"]),
            "log_gap": float(res["log_gap"]),
            "rank": int(res["rank"]),
            "wall_time_s": dt,
        }
    except Exception as exc:
        rec["methods"]["dpp_map"] = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}

    # 2. DPP-sample: 20 draws, seeds 0..19
    try:
        psis, mses, risks, times = [], [], [], []
        log_norm = None
        rank = None
        for r in range(20):
            t0 = time.perf_counter()
            res = dpp_batch(X, k, mode="sample", ridge=ridge, generator=torch.Generator().manual_seed(r))
            dt = time.perf_counter() - t0
            met = _eval_metrics(X, y, X_test, y_test, res["indices"], ridge)
            psis.append(met["psi"])
            mses.append(met["test_mse"])
            risks.append(met["excess_risk"])
            times.append(dt)
            if log_norm is None:
                log_norm = float(res["log_normalizer"])
                rank = int(res["rank"])
        psi_m, psi_s = _mean_std(psis)
        mse_m, mse_s = _mean_std(mses)
        risk_m, risk_s = _mean_std(risks)
        time_m, time_s = _mean_std(times)
        rec["methods"]["dpp_sample"] = {
            "status": "OK",
            "n_draws": 20,
            "psi_mean": psi_m,
            "psi_std": psi_s,
            "test_mse_mean": mse_m,
            "test_mse_std": mse_s,
            "excess_risk_mean": risk_m,
            "excess_risk_std": risk_s,
            "log_normalizer": log_norm,
            "rank": rank,
            "wall_time_mean_s": time_m,
            "wall_time_std_s": time_s,
            "wall_time_total_s": float(sum(times)),
        }
    except Exception as exc:
        rec["methods"]["dpp_sample"] = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}

    dm = rec["methods"]["dpp_map"]
    ds = rec["methods"]["dpp_sample"]
    ss = prior_methods["select_subset"]
    rn = prior_methods["random"]
    kc = prior_methods["kcenter_greedy"]
    if dm["status"] == ds["status"] == ss["status"] == rn["status"] == kc["status"] == "OK":
        psi_all = {
            "select_subset": ss["psi"],
            "dpp_map": dm["psi"],
            "dpp_sample": ds["psi_mean"],
            "kcenter_greedy": kc["psi"],
            "random": rn["psi_mean"],
        }
        rank = 1 + sum(1 for v in psi_all.values() if v > dm["psi"])
        rec["summary"] = {
            "dpp_map_psi_rank": rank,
            "dpp_sample_higher_mean_psi_than_random": ds["psi_mean"] > rn["psi_mean"],
        }
    else:
        rec["summary"] = {
            "dpp_map_psi_rank": None,
            "dpp_sample_higher_mean_psi_than_random": None,
        }
    return rec


def _write_summary(payload: dict, prior_by_id: dict[str, dict]) -> str:
    env = payload["environment"]
    lines = [
        "# P10 Frozen Data-Selection Benchmark — Ridge k-DPP Columns",
        "",
        "- **Spec:** `docs/P10_SELECTION_BENCHMARK.md` (new ridge k-DPP columns only, run once as-is; prior methods quoted from `reports/p10-selection-bench/results.json`, PR #1550)",
        f"- **CPU:** {env['cpu']}",
        f"- **PyTorch:** {env['torch_version']} (`torch.get_num_threads()={env['torch_num_threads']}`, Python {env['python_version']})",
        "",
    ]
    for inst in payload["instances"]:
        c = inst["config"]
        pm = prior_by_id[c["id"]]
        ss, rn, kc = pm["select_subset"], pm["random"], pm["kcenter_greedy"]
        dm, ds = inst["methods"]["dpp_map"], inst["methods"]["dpp_sample"]
        lines.append(f"## {c['id']} (seed={c['seed']}, m={c['m']}, d={c['d']}, k={c['k']}, ridge={c['ridge']}; {c['dist']})")
        lines.append("")
        lines.append("| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |")
        lines.append("|---|---:|---:|---:|---:|---|")
        lines.append(
            f"| `select_subset` (from PR #1550) | {ss['psi']:.6f} | {ss['test_mse']:.6f} | "
            f"{ss['excess_risk']:.6f} | {ss['wall_time_s']:.3f} | "
            f"loss={ss['loss']:.4f}, swaps={ss['swaps']} |"
        )
        if dm["status"] == "OK":
            lines.append(
                f"| `dpp_batch` MAP (`ridge={c['ridge']}`) | {dm['psi']:.6f} | {dm['test_mse']:.6f} | "
                f"{dm['excess_risk']:.6f} | {dm['wall_time_s']:.3f} | log_gap={dm['log_gap']:.4f} |"
            )
        else:
            lines.append(f"| `dpp_batch` MAP (`ridge={c['ridge']}`) | FAIL | FAIL | FAIL | — | {dm['reason']} |")
        if ds["status"] == "OK":
            lines.append(
                f"| `dpp_batch` sample (`ridge={c['ridge']}`, 20 draws, mean ± sd) | "
                f"{ds['psi_mean']:.6f} ± {ds['psi_std']:.6f} | "
                f"{ds['test_mse_mean']:.6f} ± {ds['test_mse_std']:.6f} | "
                f"{ds['excess_risk_mean']:.6f} ± {ds['excess_risk_std']:.6f} | "
                f"{ds['wall_time_mean_s']:.4f} ± {ds['wall_time_std_s']:.4f} (total {ds['wall_time_total_s']:.3f}) | seeds 0..19 |"
            )
        else:
            lines.append(f"| `dpp_batch` sample (`ridge={c['ridge']}`) | FAIL | FAIL | FAIL | — | {ds['reason']} |")
        lines.append(
            f"| k-center greedy (from PR #1550) | {kc['psi']:.6f} | {kc['test_mse']:.6f} | "
            f"{kc['excess_risk']:.6f} | {kc['wall_time_s']:.3f} | start=0, Euclidean |"
        )
        lines.append(
            f"| Random (from PR #1550, 20 draws, mean ± sd) | {rn['psi_mean']:.6f} ± {rn['psi_std']:.6f} | "
            f"{rn['test_mse_mean']:.6f} ± {rn['test_mse_std']:.6f} | "
            f"{rn['excess_risk_mean']:.6f} ± {rn['excess_risk_std']:.6f} | "
            f"{rn['wall_time_mean_s']:.4f} ± {rn['wall_time_std_s']:.4f} (total {rn['wall_time_total_s']:.3f}) | seeds 0..19 |"
        )
        lines.append("")
        s = inst["summary"]
        lines.append(
            f"- DPP-MAP Ψ rank among the five methods (1 = highest): **{s['dpp_map_psi_rank']}/5**; "
            f"k-DPP sampling higher mean Ψ than Random: **{s['dpp_sample_higher_mean_psi_than_random']}**."
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    prior = json.loads(PRIOR_RESULTS_PATH.read_text(encoding="utf-8"))
    prior_by_id = {inst["config"]["id"]: inst["methods"] for inst in prior["instances"]}

    cpu_name = platform.processor() or platform.machine()
    try:
        import subprocess
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            cpu_name = out
    except Exception:
        pass

    payload = {
        "environment": {
            "cpu": cpu_name,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
        },
        "prior_results_source": "reports/p10-selection-bench/results.json (PR #1550)",
        "instances": [_run_instance(cfg, prior_by_id[cfg["id"]]) for cfg in INSTANCES],
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "summary.md").write_text(_write_summary(payload, prior_by_id) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
