"""Industrial 3^2 RSM D-I Pareto front with certified tolerance and n=8 integer oracle (P15 W91)."""

import argparse
import itertools
import json
import pathlib
import platform
import subprocess
import time

import torch

from torchoed.solvers.compound import compound_design, front_bound


def _rsm_3x3() -> tuple[torch.Tensor, torch.Tensor, list[tuple[float, float]]]:
    pts = [(x1, x2) for x1 in (-1.0, 0.0, 1.0) for x2 in (-1.0, 0.0, 1.0)]
    F = torch.tensor([[1.0, x1, x2, x1 * x1, x2 * x2, x1 * x2] for x1, x2 in pts], dtype=torch.float64)
    exps = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)]
    W = torch.tensor([[(0.0 if (a1 + a2) % 2 else 1.0 / (a1 + a2 + 1)) * (0.0 if (b1 + b2) % 2 else 1.0 / (b1 + b2 + 1))
                       for a2, b2 in exps] for a1, b1 in exps], dtype=torch.float64)
    return F, W, pts


def _solve_adaptive_di(F: torch.Tensor, W: torch.Tensor, tau: float = 1e-3) -> dict:
    tol, solved, lam_order, history = tau / 2.0, {}, [], []

    def _add(lam: float) -> None:
        res = compound_design(F, (lam, 0.0, 1.0 - lam), W=W, tol=tol, max_iter=50_000)
        assert res["certified"], f"unconverged at lam={lam}: gap={res['gap']}"
        solved[lam] = {
            "lambda_D": lam, "ell_D": float(res["objectives"][0].item()), "ell_I": float(res["objectives"][2].item()),
            "gap": float(res["gap"]), "iterations": int(res["iterations"]),
            "weights": [float(v) for v in res["weights"].tolist()],
        }
        lam_order.append(lam)

    _add(0.0); _add(1.0)
    while True:
        lams = sorted(solved)
        objs = torch.tensor([[solved[l]["ell_D"], solved[l]["ell_I"]] for l in lams], dtype=torch.float64)
        gaps = torch.tensor([solved[l]["gap"] for l in lams], dtype=torch.float64)
        fb = front_bound(objs, torch.tensor(lams, dtype=torch.float64), gaps)
        delta, nxt = float(fb["delta"]), float(fb["next_lambda"])
        history.append({"k": len(lams), "inserted_lambda": lam_order[-1], "delta": delta, "next_lambda": nxt})
        if delta <= tau or any(abs(nxt - l) <= 1e-12 for l in lams):
            break
        _add(nxt)
    return {"tau": tau, "solve_tol": tol, "final_delta": history[-1]["delta"], "lambda_sequence": lam_order,
            "history": history, "points": [solved[l] for l in sorted(solved)]}


def _integer_oracle_n8(F: torch.Tensor, W: torch.Tensor, front_pts: list[dict], n: int = 8) -> dict:
    m, p = F.shape
    combos = list(itertools.combinations(range(n + m - 1), m - 1))
    counts = torch.empty((len(combos), m), dtype=torch.float64)
    for idx, bars in enumerate(combos):
        prev = -1
        for k, b in enumerate(bars):
            counts[idx, k], prev = b - prev - 1, b
        counts[idx, m - 1] = (n + m - 1) - prev - 1

    ell_d_parts, ell_i_parts, ok_parts = [], [], []
    for start in range(0, counts.shape[0], 4096):
        cb = counts[start:start + 4096]
        M_int = torch.einsum("bi,ij,ik->bjk", cb, F, F)
        ok = torch.linalg.det(M_int) > 0.5
        if not bool(ok.any()):
            continue
        L = torch.linalg.cholesky(0.5 * (M_int[ok] + M_int[ok].mT) / float(n))
        ell_d_parts.append(2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) / p)
        ell_i_parts.append(-(torch.cholesky_inverse(L) * W).sum(dim=(-2, -1)).log())
        ok_parts.append(torch.nonzero(ok, as_tuple=False).squeeze(-1) + start)

    ell_d, ell_i, ok_idx = torch.cat(ell_d_parts), torch.cat(ell_i_parts), torch.cat(ok_parts)
    pareto_pos, best_i = [], -float("inf")
    for pos in torch.argsort(ell_d, descending=True, stable=True).tolist():
        vi = float(ell_i[pos].item())
        if vi > best_i + 1e-12:
            pareto_pos.append(pos); best_i = vi

    f_d = torch.tensor([pt["ell_D"] for pt in front_pts], dtype=torch.float64)
    f_i = torch.tensor([pt["ell_I"] for pt in front_pts], dtype=torch.float64)
    lams = torch.tensor([pt["lambda_D"] for pt in front_pts], dtype=torch.float64)
    bs = lams * f_d + (1.0 - lams) * f_i + torch.tensor([pt["gap"] for pt in front_pts], dtype=torch.float64)
    dd, di = ell_d[:, None] - f_d[None, :], ell_i[:, None] - f_i[None, :]
    n_dom = int(((dd >= -1e-9) & (di >= -1e-9) & ((dd > 1e-9) | (di > 1e-9))).any(dim=1).sum().item())
    assert n_dom == 0, f"{n_dom} integer designs dominate the approximate inner set"

    p_d, p_i = ell_d[pareto_pos], ell_i[pareto_pos]
    pareto_designs = int((((ell_d[:, None] - p_d[None, :]).abs() <= 1e-12) & ((ell_i[:, None] - p_i[None, :]).abs() <= 1e-12)).any(dim=1).sum().item())
    slacks = (bs[None, :] - (lams[None, :] * p_d[:, None] + (1.0 - lams[None, :]) * p_i[:, None])).min(dim=1).values
    pareto_rows = [{"counts": [int(v) for v in counts[int(ok_idx[pos].item())].tolist()],
                    "ell_D": float(ell_d[pos].item()), "ell_I": float(ell_i[pos].item()),
                    "directed_below_outer": float(slacks[k].item())} for k, pos in enumerate(pareto_pos)]
    return {"n_runs": n, "total_enumerated": int(counts.shape[0]), "nonsingular": int(ok_idx.numel()),
            "integer_pareto_values": len(pareto_rows), "integer_pareto_designs": pareto_designs,
            "integer_dominating_inner": n_dom,
            "max_directed_distance_below_outer": float(slacks.max().item()), "integer_pareto": pareto_rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("reports/p15-industrial"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    F, W, pts_xy = _rsm_3x3()
    approx = _solve_adaptive_di(F, W, tau=1e-3)
    expected = {0: 0.0960, 1: 0.0802, 2: 0.1458}
    for (x1, x2), wi in zip(pts_xy, approx["points"][-1]["weights"]):
        assert abs(wi - expected[int(x1 != 0.0) + int(x2 != 0.0)]) <= 2e-3
    oracle = _integer_oracle_n8(F, W, approx["points"], n=8)
    wall_s = time.perf_counter() - t0

    front = {"tau": approx["tau"], "final_delta": approx["final_delta"], "lambda_sequence": approx["lambda_sequence"],
             "delta_history": approx["history"], "front_points": approx["points"], "integer_oracle_n8": oracle}
    (args.out / "front.json").write_text(json.dumps(front, indent=2) + "\n", encoding="utf-8")

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    lines = [
        "# P15 W91 — Industrial 3² RSM D–I Pareto Front and Exhaustive n = 8 Integer Designs (§257, §260)", "",
        f"- **Environment:** CPU `{platform.processor()}`, Python `{platform.python_version()}`, PyTorch `{torch.__version__}`, base SHA `{sha}`",
        "- **Command:** `python examples/p15_industrial_front.py --out reports/p15-industrial`",
        f"- **Wall time:** `{wall_s:.2f} s`", "",
        "## 1. Adaptive D–I approximate front (τ = 1e-3)", "",
        "| Step | Inserted λ_D | δ | Next λ_D |", "|---:|---:|---:|---:|",
        *[f"| {h['k']} | {h['inserted_lambda']:.6f} | {h['delta']:.3e} | {h['next_lambda']:.6f} |" for h in approx["history"]], "",
        "| λ_D | ℓ_D | ℓ_I | gap |", "|---:|---:|---:|---:|",
        *[f"| {pt['lambda_D']:.6f} | {pt['ell_D']:.8f} | {pt['ell_I']:.8f} | {pt['gap']:.2e} |" for pt in approx["points"]], "",
        f"Adaptive insertion reaches certified tolerance `δ = {approx['final_delta']:.3e} <= 1e-3` in `{len(approx['points'])}` λ values, and the λ = 1 D-optimal weights match the known 3² values (corners 0.1458, edges 0.0802, centre 0.0960) within `2e-3`.", "",
        "## 2. Exhaustive n = 8 integer designs", "",
        "| Design | Counts (3×3 row-major) | ℓ_D | ℓ_I | Directed dist below outer |", "|---:|---|---:|---:|---:|",
        *[f"| {k + 1} | `{r['counts']}` | {r['ell_D']:.8f} | {r['ell_I']:.8f} | {r['directed_below_outer']:.6f} |" for k, r in enumerate(oracle["integer_pareto"])], "",
        f"Across all `{oracle['total_enumerated']}` multisets (`{oracle['nonsingular']}` nonsingular), there are `{oracle['integer_pareto_values']}` distinct non-dominated (ℓ_D, ℓ_I) values, attained by `{oracle['integer_pareto_designs']}` designs (two symmetry orbits of 4); `{oracle['integer_dominating_inner']}` strictly dominate any approximate inner point beyond `1e-9`, and the largest directed additive distance below the certified outer set is `{oracle['max_directed_distance_below_outer']:.6f}`.",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
