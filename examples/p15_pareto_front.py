"""Reproducible D-A Pareto fronts and exhaustive integer dominance oracle (P15 W91, §257)."""

import argparse
import itertools
import json
import math
import pathlib
import platform
import subprocess
import time

import torch

from torchoed.solvers.compound import compound_design, epsilon_constraint_design, front_bound
from p15_cost_tradeoff import format_cost_markdown, run_cost_tradeoff


def _quad1d() -> torch.Tensor:
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), dim=1)


def _quad2d_3x3() -> torch.Tensor:
    return torch.tensor(
        [[1.0, x1, x2, x1 * x2, x1 * x1, x2 * x2] for x1 in (-1.0, 0.0, 1.0) for x2 in (-1.0, 0.0, 1.0)],
        dtype=torch.float64,
    )


def _solve_weighted_front(F: torch.Tensor, n_weights: int = 21) -> tuple[list[dict], float, float]:
    res_a = compound_design(F, (0.0, 1.0, 0.0), tol=1e-12, max_iter=50_000)
    res_d = compound_design(F, (1.0, 0.0, 0.0), tol=1e-12, max_iter=50_000)
    r_d, r_a = float(res_d["objectives"][0].item()), float(res_a["objectives"][1].item())
    points = []
    for i in range(n_weights):
        lam_d = i / (n_weights - 1)
        lam_a = 1.0 - lam_d
        res = res_a if i == 0 else (res_d if i == n_weights - 1 else compound_design(F, (lam_d, lam_a, 0.0), tol=1e-12, max_iter=50_000))
        ell_d, ell_a = float(res["objectives"][0].item()), float(res["objectives"][1].item())
        points.append({
            "kind": "weighted", "lambda_D": lam_d, "epsilon": None,
            "weights": [float(v) for v in res["weights"].tolist()],
            "ell_D": ell_d, "ell_A": ell_a, "e_D": math.exp(ell_d - r_d), "e_A": math.exp(ell_a - r_a),
            "gap": float(res["gap"]), "mu": None if lam_d == 0.0 else lam_a / lam_d,
        })
    return points, r_d, r_a


def _solve_adaptive_front(F: torch.Tensor, tau: float = 1e-3) -> tuple[list[dict], float, float, list[float], list[dict], float]:
    tol = min(tau / 2.0, 1e-10)
    solved: dict[float, dict] = {}
    lam_seq: list[float] = []
    history: list[dict] = []

    def _add(lam_d: float) -> None:
        res = compound_design(F, (lam_d, 1.0 - lam_d, 0.0), tol=tol, max_iter=50_000)
        assert res["certified"], f"unconverged at lam={lam_d}: gap={res['gap']}"
        solved[lam_d] = {
            "kind": "weighted", "lambda_D": lam_d, "epsilon": None,
            "weights": [float(v) for v in res["weights"].tolist()],
            "ell_D": float(res["objectives"][0].item()), "ell_A": float(res["objectives"][1].item()),
            "gap": float(res["gap"]), "mu": None if lam_d == 0.0 else (1.0 - lam_d) / lam_d,
        }
        lam_seq.append(lam_d)

    _add(0.0); _add(1.0)
    r_a, r_d = solved[0.0]["ell_A"], solved[1.0]["ell_D"]
    while True:
        lams = sorted(solved)
        objs = torch.tensor([[solved[l]["ell_D"], solved[l]["ell_A"]] for l in lams], dtype=torch.float64)
        gaps = torch.tensor([solved[l]["gap"] for l in lams], dtype=torch.float64)
        fb = front_bound(objs, torch.tensor(lams, dtype=torch.float64), gaps)
        delta, nxt = float(fb["delta"]), float(fb["next_lambda"])
        history.append({"k": len(lams), "inserted_lambda": lam_seq[-1], "delta": delta, "next_lambda": nxt})
        if delta <= tau or any(abs(nxt - l) <= 1e-12 for l in lams):
            break
        _add(nxt)

    pts = []
    for l in sorted(solved):
        pt = dict(solved[l])
        pt["e_D"], pt["e_A"] = math.exp(pt["ell_D"] - r_d), math.exp(pt["ell_A"] - r_a)
        pts.append(pt)
    return pts, r_d, r_a, lam_seq, history, history[-1]["delta"]


def _dominance_violation(pts: list[dict], tol: float = 1e-8) -> float:
    max_viol = 0.0
    for i, a in enumerate(pts):
        for j, b in enumerate(pts):
            if i == j:
                continue
            dd, da = b["e_D"] - a["e_D"], b["e_A"] - a["e_A"]
            if dd >= -tol and da >= -tol and max(dd, da) > tol:
                max_viol = max(max_viol, min(dd, da) if (dd > tol and da > tol) else max(dd, da))
    return max_viol


def _integer_oracle_3x3(F: torch.Tensor, approx_pts: list[dict], r_d: float, r_a: float, n: int = 9) -> dict:
    m, p = F.shape
    combos = list(itertools.combinations(range(n + m - 1), m - 1))
    counts = torch.empty((len(combos), m), dtype=torch.float64)
    for idx, bars in enumerate(combos):
        prev = -1
        for k, b in enumerate(bars):
            counts[idx, k] = b - prev - 1
            prev = b
        counts[idx, m - 1] = (n + m - 1) - prev - 1

    ell_d_parts, ell_a_parts, idx_parts = [], [], []
    for start in range(0, counts.shape[0], 4096):
        c_b = counts[start:start + 4096]
        M_int = torch.einsum("bi,ij,ik->bjk", c_b, F, F)
        ok = torch.linalg.det(M_int) > 0.5
        if not bool(ok.any()):
            continue
        M_ok = M_int[ok] / float(n)
        L = torch.linalg.cholesky(0.5 * (M_ok + M_ok.mT))
        Minv = torch.cholesky_inverse(L)
        ell_d_parts.append(2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) / p)
        ell_a_parts.append(-Minv.diagonal(dim1=-2, dim2=-1).sum(dim=-1).log())
        idx_parts.append(torch.nonzero(ok, as_tuple=False).squeeze(-1) + start)

    ell_d, ell_a, ok_idx = torch.cat(ell_d_parts), torch.cat(ell_a_parts), torch.cat(idx_parts)
    e_d, e_a = torch.exp(ell_d - r_d), torch.exp(ell_a - r_a)
    pareto_pos, best_a = [], -float("inf")
    for pos in torch.argsort(ell_d, descending=True, stable=True).tolist():
        val_a = float(ell_a[pos].item())
        if val_a > best_a + 1e-12:
            pareto_pos.append(pos)
            best_a = val_a

    approx_ed = torch.tensor([pt["e_D"] for pt in approx_pts], dtype=torch.float64)
    approx_ea = torch.tensor([pt["e_A"] for pt in approx_pts], dtype=torch.float64)
    approx_ld = torch.tensor([pt["ell_D"] for pt in approx_pts], dtype=torch.float64)
    approx_la = torch.tensor([pt["ell_A"] for pt in approx_pts], dtype=torch.float64)
    dd, da = e_d[:, None] - approx_ed[None, :], e_a[:, None] - approx_ea[None, :]
    dom_mask = (dd >= -1e-9) & (da >= -1e-9) & ((dd > 1e-9) | (da > 1e-9))
    n_dom = int(dom_mask.any(dim=1).sum().item())
    max_dom = float(torch.where(dom_mask, torch.maximum(dd, da), torch.zeros_like(dd)).max().item()) if n_dom else 0.0
    dists = torch.hypot(ell_d[pareto_pos, None] - approx_ld[None, :], ell_a[pareto_pos, None] - approx_la[None, :]).min(dim=1).values
    pareto_pts = [
        {"counts": [int(v) for v in counts[int(ok_idx[pos].item())].tolist()],
         "ell_D": float(ell_d[pos].item()), "ell_A": float(ell_a[pos].item()),
         "e_D": float(e_d[pos].item()), "e_A": float(e_a[pos].item()), "dist_ell": float(dists[k].item())}
        for k, pos in enumerate(pareto_pos)
    ]
    return {
        "n_runs": n, "total_enumerated": int(counts.shape[0]), "nonsingular": int(ok_idx.numel()),
        "integer_pareto_count": len(pareto_pts), "integer_dominating_approx_beyond_1e-9": n_dom,
        "max_dominance_margin": max_dom, "max_ell_distance_to_approx_front": float(dists.max().item()),
        "integer_pareto": pareto_pts,
    }


def _rep_table(pts: list[dict], indices: list[int], include_w: bool = False) -> list[str]:
    hdr = "| Point | λ_D / ε | w_end | e_D | e_A | gap | μ |" if include_w else "| Point | Kind | λ_D / ε | e_D | e_A | gap | μ |"
    sep = "|---:|---:|---:|---:|---:|---:|---:|" if include_w else "|---:|---|---:|---:|---:|---:|---:|"
    lines = [hdr, sep]
    for idx in indices:
        pt = pts[idx]
        param = f"λ={pt['lambda_D']:.2f}" if pt["kind"] == "weighted" else f"ε={pt['epsilon']:.4f}"
        mu_s = "∞" if pt["mu"] is None else f"{pt['mu']:.4g}"
        row = (f"| {idx} | {param} | {pt['weights'][0]:.8f} | {pt['e_D']:.8f} | {pt['e_A']:.8f} | {pt['gap']:.2e} | {mu_s} |"
               if include_w else f"| {idx} | {pt['kind']} | {param} | {pt['e_D']:.8f} | {pt['e_A']:.8f} | {pt['gap']:.2e} | {mu_s} |")
        lines.append(row)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("reports/p15-front"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    a_pts, a_rd, a_ra = _solve_weighted_front(_quad1d(), 21)
    assert all(0.25 - 1e-8 <= pt["weights"][0] <= 1.0 / 3.0 + 1e-8 for pt in a_pts)
    assert abs(a_pts[10]["weights"][0] - 5.0 / 18.0) <= 1e-8

    F2 = _quad2d_3x3()
    i_wpts, i_rd, i_ra, i_lseq, i_dhist, i_delta = _solve_adaptive_front(F2, tau=1e-3)
    assert i_delta <= 1e-3
    e_a_d = i_wpts[-1]["e_A"]
    i_epts = []
    for k in range(10):
        eps = e_a_d + k * (0.999 - e_a_d) / 9.0
        res = epsilon_constraint_design(F2, eps, tol=1e-12, max_iter=50_000)
        ell_d, ell_a = float(res["objectives"][0].item()), float(res["objectives"][1].item())
        i_epts.append({
            "kind": "epsilon", "lambda_D": None, "epsilon": float(eps),
            "weights": [float(v) for v in res["weights"].tolist()],
            "ell_D": ell_d, "ell_A": ell_a, "e_D": math.exp(ell_d - i_rd), "e_A": math.exp(ell_a - i_ra),
            "gap": float(res["gap"]), "mu": float(res["mu"]),
        })
    i_all = i_wpts + i_epts
    i_dom_viol = _dominance_violation(i_all, tol=1e-8)
    assert i_dom_viol <= 1e-8
    oracle = _integer_oracle_3x3(F2, i_all, i_rd, i_ra, n=9)
    assert oracle["integer_dominating_approx_beyond_1e-9"] == 0
    wall_s = time.perf_counter() - t0
    cost_res = run_cost_tradeoff()

    front = {
        "analytic_quad1d": {"r_D": a_rd, "r_A": a_ra, "w_range_ok": True, "lambda_half_w_err": abs(a_pts[10]["weights"][0] - 5.0 / 18.0), "max_gap": max(pt["gap"] for pt in a_pts), "points": a_pts},
        "industrial_quad2d_3x3": {
            "tau": 1e-3, "final_delta": i_delta, "lambda_sequence": i_lseq, "delta_history": i_dhist,
            "r_D": i_rd, "r_A": i_ra, "max_dominance_violation": i_dom_viol,
            "max_gap_weighted": max(pt["gap"] for pt in i_wpts), "max_gap_epsilon": max(pt["gap"] for pt in i_epts),
            "points": i_all,
        },
        "integer_oracle_n9": oracle,
        "cost_tradeoff_262": cost_res,
    }
    (args.out / "front.json").write_text(json.dumps(front, indent=2) + "\n", encoding="utf-8")

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    rep_idx = sorted({0, len(i_wpts) // 2, len(i_wpts) - 1, len(i_wpts), len(i_all) - 1})
    summary = [
        "# P15 W91 — Adaptive D–A Pareto Front, Integer Dominance Oracle, and Cost–Information Front (§257, §260, §262)", "",
        f"- **Environment:** CPU `{platform.processor()}`, Python `{platform.python_version()}`, PyTorch `{torch.__version__}`, base SHA `{sha}`",
        "- **Command:** `python examples/p15_pareto_front.py --out reports/p15-front`",
        f"- **Wall time (D–A + integer oracle):** `{wall_s:.2f} s`", "",
        "## 1. Analytic case (§257 (d): quadratic on {-1, 0, 1})", "",
        *_rep_table(a_pts, [0, 3, 7, 10, 13, 17, 20], include_w=True), "",
        f"Every weighted point satisfies `w ∈ [1/4, 1/3]` within `1e-8`, `λ_D = 0.5` gives `w = {a_pts[10]['weights'][0]:.12f}` (error `{abs(a_pts[10]['weights'][0] - 5.0/18.0):.2e}` vs `5/18`), and the maximum §257 (b) gap is `{front['analytic_quad1d']['max_gap']:.2e}`.", "",
        "## 2. Industrial case — adaptive D–A front to δ ≤ 1e-3 (§260 (a))", "",
        *_rep_table(i_all, rep_idx, include_w=False), "",
        f"Adaptive §260 (a) insertion reaches `δ = {i_delta:.3e} <= 1e-3` in `{len(i_wpts)}` λ values (max weighted gap `{front['industrial_quad2d_3x3']['max_gap_weighted']:.2e}`, 10 ε-constraint points max gap `{front['industrial_quad2d_3x3']['max_gap_epsilon']:.2e}`), and the pairwise dominance check finds max violation `{i_dom_viol:.2e}` (PASS, ≤ `1e-8`).", "",
        "## 3. Exhaustive integer oracle (n = 9 on 3×3 grid)", "",
        f"- Enumerated `{oracle['total_enumerated']}` multisets (`C(17, 9)`), `{oracle['nonsingular']}` nonsingular, `{oracle['integer_pareto_count']}` integer-Pareto designs.",
        f"- Integer designs dominating any approximate front point beyond `1e-9`: `{oracle['integer_dominating_approx_beyond_1e-9']}` (PASS).",
        f"- Max Euclidean distance from integer-Pareto designs to the approximate front in ℓ-space: `{oracle['max_ell_distance_to_approx_front']:.6f}`.", "",
        *format_cost_markdown(cost_res), "",
        "## 5. Scope note", "",
        "The robust multi-objective variant is out of scope for W91 and requires a §257 extension.",
    ]
    (args.out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
