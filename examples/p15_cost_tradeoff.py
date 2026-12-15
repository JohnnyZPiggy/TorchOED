"""Adaptive cost-information D-optimal front on 21-point quadratic regression (§260, §262)."""

import argparse
import json
import pathlib
import platform
import subprocess
import time

import torch

from torchoed import approximate_design
from torchoed.solvers.compound import cost_constrained_d_design, cost_front_bound


def run_cost_tradeoff(tau: float = 1e-2, max_solves: int = 64) -> dict:
    t0 = time.perf_counter()
    x = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    costs = 1.0 + x.square()
    d_opt = approximate_design(F, "D", tol=1e-12, max_iter=50_000)
    b_d = float((costs * d_opt["weights"]).sum().item())
    a, b = float(costs.min().item()) + 0.05, b_d
    solve_tol = tau / 4.0
    solved: dict[float, dict] = {}
    history: list[dict] = []

    def _add(bud: float) -> None:
        res = cost_constrained_d_design(F, costs, bud, tol=solve_tol, max_iter=50_000)
        solved[bud] = {
            "budget": bud, "ell_D": float(res["objective"]), "cost": float(res["cost"]),
            "nu": float(res["nu"]), "gap": float(res["gap"]), "certified": bool(res["certified"]),
            "iterations": int(res["iterations"]),
        }

    _add(a); _add(b)
    hit_cap = False
    while True:
        bs = sorted(solved)
        bt = torch.tensor(bs, dtype=torch.float64)
        vt = torch.tensor([solved[k]["ell_D"] for k in bs], dtype=torch.float64)
        st = torch.tensor([solved[k]["nu"] for k in bs], dtype=torch.float64)
        gt = torch.tensor([solved[k]["gap"] for k in bs], dtype=torch.float64)
        fb = cost_front_bound(bt, vt, st, gt)
        history.append({"k": len(bs), "gap": fb["gap"], "next_budget": fb["next_budget"]})
        if fb["gap"] <= tau:
            break
        if len(bs) >= max_solves:
            hit_cap = True
            break
        _add(fb["next_budget"])

    rows = [solved[k] for k in sorted(solved)]
    for r0, r1 in zip(rows[:-1], rows[1:]):
        assert r1["ell_D"] + r1["gap"] >= r0["ell_D"] - 1e-9, "non-decreasing violated"
    for r0, r1, r2 in zip(rows[:-2], rows[1:-1], rows[2:]):
        frac = (r1["budget"] - r0["budget"]) / (r2["budget"] - r0["budget"])
        secant = r0["ell_D"] + frac * (r2["ell_D"] - r0["ell_D"])
        assert r1["ell_D"] + r1["gap"] >= secant - 1e-9, "concavity violated"

    return {
        "tau": tau, "solve_tol": solve_tol, "c_min": float(costs.min().item()), "B_D": b_d,
        "interval": [a, b], "budget_count": len(rows), "final_gap": history[-1]["gap"],
        "hit_cap": hit_cap, "wall_s": time.perf_counter() - t0, "history": history, "rows": rows,
    }


def format_cost_markdown(res: dict) -> list[str]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return [
        "## 4. Adaptive cost–information front (§260 (b), §262 (c))", "",
        f"- **Environment:** CPU `{platform.processor()}`, Python `{platform.python_version()}`, PyTorch `{torch.__version__}`, base SHA `{sha}`",
        "- **Command:** `python examples/p15_cost_tradeoff.py`",
        f"- **Wall time:** `{res['wall_s']:.2f} s` · `B_D = {res['B_D']:.6f}` · interval `[{res['interval'][0]:.2f}, {res['interval'][1]:.6f}]` · budgets `{res['budget_count']}` · final gap `{res['final_gap']:.4e}` (τ = `{res['tau']}`, hit cap: `{res['hit_cap']}`)", "",
        "| Budget B | ℓ_D | Cost | ν | Certificate G |", "|---:|---:|---:|---:|---:|",
        *[f"| {r['budget']:.6f} | {r['ell_D']:.8f} | {r['cost']:.6f} | {r['nu']:.6f} | {r['gap']:.2e} |" for r in res["rows"]], "",
        f"Adaptive bisection certifies the cost–information front to `gap = {res['final_gap']:.4e} <= {res['tau']}` in `{res['budget_count']}` budgets, and the returned values satisfy monotonicity and concavity within the certificates.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args()
    res = run_cost_tradeoff()
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("\n".join(format_cost_markdown(res)))


if __name__ == "__main__":
    main()
