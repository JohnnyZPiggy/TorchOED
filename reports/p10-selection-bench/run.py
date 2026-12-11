"""Frozen P10 data-selection benchmark (docs/P10_SELECTION_BENCHMARK.md, Issue #1525)."""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

import torch

from torchoed.selection import select_subset

OUT_DIR = Path(__file__).resolve().parent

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


def _kcenter_greedy(X: torch.Tensor, k: int) -> torch.Tensor:
    chosen = [0]
    min_d2 = (X - X[0]).pow(2).sum(dim=1)
    min_d2[0] = -1.0
    for _ in range(1, k):
        nxt = int(min_d2.argmax().item())
        chosen.append(nxt)
        min_d2[nxt] = -1.0
        d2 = (X - X[nxt]).pow(2).sum(dim=1)
        min_d2 = torch.minimum(min_d2, d2)
    return torch.tensor(chosen, dtype=torch.long)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    return float(t.mean().item()), float(t.std(unbiased=True).item())


def _run_instance(cfg: dict) -> dict:
    X, y, X_test, y_test = _make_instance(cfg)
    m, k, ridge = cfg["m"], cfg["k"], cfg["ridge"]
    rec: dict = {"config": cfg, "methods": {}}

    # 1. select_subset
    try:
        t0 = time.perf_counter()
        res = select_subset(X, k, ridge=ridge)
        dt = time.perf_counter() - t0
        met = _eval_metrics(X, y, X_test, y_test, res["subset"], ridge)
        rec["methods"]["select_subset"] = {
            "status": "OK",
            **met,
            "value": float(res["value"]),
            "greedy_value": float(res["greedy_value"]),
            "upper": float(res["upper"]),
            "loss": float(res["loss"]),
            "swaps": int(res["swaps"]),
            "iterations": int(res["iterations"]),
            "reason": str(res["reason"]),
            "wall_time_s": dt,
        }
    except Exception as exc:
        rec["methods"]["select_subset"] = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}

    # 2. Random (20 subsets, seeds 0..19)
    try:
        psis, mses, risks, times = [], [], [], []
        for r in range(20):
            t0 = time.perf_counter()
            sub = torch.randperm(m, generator=torch.Generator().manual_seed(r))[:k]
            dt = time.perf_counter() - t0
            met = _eval_metrics(X, y, X_test, y_test, sub, ridge)
            psis.append(met["psi"])
            mses.append(met["test_mse"])
            risks.append(met["excess_risk"])
            times.append(dt)
        psi_m, psi_s = _mean_std(psis)
        mse_m, mse_s = _mean_std(mses)
        risk_m, risk_s = _mean_std(risks)
        time_m, time_s = _mean_std(times)
        rec["methods"]["random"] = {
            "status": "OK",
            "n_draws": 20,
            "psi_mean": psi_m,
            "psi_std": psi_s,
            "test_mse_mean": mse_m,
            "test_mse_std": mse_s,
            "excess_risk_mean": risk_m,
            "excess_risk_std": risk_s,
            "wall_time_mean_s": time_m,
            "wall_time_std_s": time_s,
            "wall_time_total_s": float(sum(times)),
        }
    except Exception as exc:
        rec["methods"]["random"] = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}

    # 3. k-center greedy
    try:
        t0 = time.perf_counter()
        sub = _kcenter_greedy(X, k)
        dt = time.perf_counter() - t0
        met = _eval_metrics(X, y, X_test, y_test, sub, ridge)
        rec["methods"]["kcenter_greedy"] = {"status": "OK", **met, "wall_time_s": dt}
    except Exception as exc:
        rec["methods"]["kcenter_greedy"] = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}

    # Summary rankings
    ss = rec["methods"]["select_subset"]
    rn = rec["methods"]["random"]
    kc = rec["methods"]["kcenter_greedy"]
    if ss["status"] == rn["status"] == kc["status"] == "OK":
        psi_map = {"select_subset": ss["psi"], "random": rn["psi_mean"], "kcenter_greedy": kc["psi"]}
        mse_map = {"select_subset": ss["test_mse"], "random": rn["test_mse_mean"], "kcenter_greedy": kc["test_mse"]}
        highest_psi = max(psi_map, key=psi_map.get) == "select_subset"
        mse_order = sorted(mse_map, key=mse_map.get)
        mse_rank = mse_order.index("select_subset") + 1
        rec["summary"] = {"select_subset_highest_psi": highest_psi, "select_subset_test_mse_rank": mse_rank}
    else:
        rec["summary"] = {"select_subset_highest_psi": None, "select_subset_test_mse_rank": None}
    return rec


def _write_summary(payload: dict) -> str:
    env = payload["environment"]
    lines = [
        "# P10 Frozen Data-Selection Benchmark Results",
        "",
        f"- **Spec:** `docs/P10_SELECTION_BENCHMARK.md` (run once, as-is, merged `select_subset` defaults)",
        f"- **CPU:** {env['cpu']}",
        f"- **PyTorch:** {env['torch_version']} (`torch.get_num_threads()={env['torch_num_threads']}`, Python {env['python_version']})",
        "",
    ]
    for inst in payload["instances"]:
        c = inst["config"]
        ss = inst["methods"]["select_subset"]
        rn = inst["methods"]["random"]
        kc = inst["methods"]["kcenter_greedy"]
        lines.append(f"## {c['id']} (seed={c['seed']}, m={c['m']}, d={c['d']}, k={c['k']}, ridge={c['ridge']}; {c['dist']})")
        lines.append("")
        lines.append("| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |")
        lines.append("|---|---:|---:|---:|---:|---|")
        if ss["status"] == "OK":
            notes = (
                f"greedy={ss['greedy_value']:.4f}, upper={ss['upper']:.4f}, "
                f"loss={ss['loss']:.4f}, swaps={ss['swaps']}, iter={ss['iterations']} ({ss['reason']})"
            )
            lines.append(
                f"| `select_subset` | {ss['psi']:.6f} | {ss['test_mse']:.6f} | "
                f"{ss['excess_risk']:.6f} | {ss['wall_time_s']:.3f} | {notes} |"
            )
        else:
            lines.append(f"| `select_subset` | FAIL | FAIL | FAIL | — | {ss['reason']} |")
        if rn["status"] == "OK":
            lines.append(
                f"| Random (20 draws, mean ± sd) | {rn['psi_mean']:.6f} ± {rn['psi_std']:.6f} | "
                f"{rn['test_mse_mean']:.6f} ± {rn['test_mse_std']:.6f} | "
                f"{rn['excess_risk_mean']:.6f} ± {rn['excess_risk_std']:.6f} | "
                f"{rn['wall_time_mean_s']:.4f} ± {rn['wall_time_std_s']:.4f} (total {rn['wall_time_total_s']:.3f}) | seeds 0..19 |"
            )
        else:
            lines.append(f"| Random | FAIL | FAIL | FAIL | — | {rn['reason']} |")
        if kc["status"] == "OK":
            lines.append(
                f"| k-center greedy | {kc['psi']:.6f} | {kc['test_mse']:.6f} | "
                f"{kc['excess_risk']:.6f} | {kc['wall_time_s']:.3f} | start=0, Euclidean |"
            )
        else:
            lines.append(f"| k-center greedy | FAIL | FAIL | FAIL | — | {kc['reason']} |")
        lines.append("")
        s = inst["summary"]
        lines.append(
            f"- `select_subset` highest Ψ: **{s['select_subset_highest_psi']}**; "
            f"`select_subset` test MSE rank (1 = lowest): **{s['select_subset_test_mse_rank']}/3**."
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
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
        "instances": [],
    }
    for cfg in INSTANCES:
        print(f"Running {cfg['id']} (m={cfg['m']}, d={cfg['d']}, k={cfg['k']}, ridge={cfg['ridge']})...", flush=True)
        rec = _run_instance(cfg)
        payload["instances"].append(rec)
        ss = rec["methods"]["select_subset"]
        print(f"  done {cfg['id']}: select_subset status={ss['status']} time={ss.get('wall_time_s', 0.0):.2f}s", flush=True)

    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "summary.md").write_text(_write_summary(payload), encoding="utf-8")
    print("Wrote results.json and summary.md", flush=True)


if __name__ == "__main__":
    main()
