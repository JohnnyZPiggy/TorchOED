"""Certified robust (maximin over scenarios) D-A Pareto front example (P15 W91, §264)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import time

import torch

from torchoed.solvers.approximate import approximate_design
from torchoed.solvers.compound import compound_design, front_bound, robust_compound_design

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "p15-robust"


def _scenario_refs(F: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    S, p = int(v.shape[0]), int(F.shape[1])
    refs = F.new_empty((S, 2, 2))
    for s in range(S):
        Fs = v[s].sqrt()[:, None] * F
        rd = approximate_design(Fs, "D", tol=1e-12)
        Md = (Fs * rd["weights"][:, None]).T @ Fs
        Ld = torch.linalg.cholesky(0.5 * (Md + Md.T))
        lo_d = float(2.0 * Ld.diagonal().log().sum().item() / p)
        refs[s, 0, 0], refs[s, 0, 1] = lo_d, lo_d - math.log(float(rd["efficiency_bound"]))
        ra = approximate_design(Fs, "A", tol=1e-12)
        Ma = (Fs * ra["weights"][:, None]).T @ Fs
        La = torch.linalg.cholesky(0.5 * (Ma + Ma.T))
        lo_a = -math.log(float(torch.cholesky_inverse(La).diagonal().sum().item()))
        refs[s, 1, 0], refs[s, 1, 1] = lo_a, lo_a - math.log(float(ra["efficiency_bound"]))
    return refs


def _eval_robust_obj(F: torch.Tensor, v: torch.Tensor, refs: torch.Tensor, xi: torch.Tensor) -> tuple[float, float, list[int], list[int]]:
    p = int(F.shape[1])
    M_s = torch.einsum("si,ij,ik->sjk", v * xi[None, :], F, F)
    L_s = torch.linalg.cholesky(0.5 * (M_s + M_s.mT))
    T_s = torch.cholesky_inverse(L_s).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    eD = 2.0 * L_s.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) / p - refs[:, 0, 1]
    eA = -T_s.log() - refs[:, 1, 1]
    psi_D, psi_A = float(eD.min().item()), float(eA.min().item())
    act_D = [s + 1 for s in range(int(v.shape[0])) if float(eD[s].item()) <= psi_D + 1e-4]
    act_A = [s + 1 for s in range(int(v.shape[0])) if float(eA[s].item()) <= psi_A + 1e-4]
    return psi_D, psi_A, act_D, act_A


def main() -> None:
    t0 = time.perf_counter()
    x = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    v = torch.stack((torch.ones_like(x), 1.0 / (1.0 + x.square()), torch.exp(x)), dim=0)
    refs = _scenario_refs(F, v)

    tau, cap = 1e-2, 40
    solved: dict[float, dict] = {}
    lam_seq: list[float] = []
    history: list[dict] = []

    def _add(lam: float) -> None:
        res = robust_compound_design(F, v, lam, references=refs, tol=tau / 2.0, max_iter=20_000)
        psi_D, psi_A, act_D, act_A = _eval_robust_obj(F, v, refs, res["weights"])
        solved[lam] = {
            "lambda": lam,
            "psi_D": float(res["objectives"][0].item()),
            "psi_A": float(res["objectives"][1].item()),
            "gap": float(res["gap"]),
            "iterations": int(res["iterations"]),
            "converged": bool(res["converged"]),
            "active_D": act_D,
            "active_A": act_A,
            "weights": [float(w) for w in res["weights"].tolist()],
        }
        lam_seq.append(lam)

    _add(0.0)
    _add(1.0)
    hit_cap = False
    while True:
        lams = sorted(solved)
        objs = torch.tensor([[solved[l]["psi_D"], solved[l]["psi_A"]] for l in lams], dtype=torch.float64)
        gaps = torch.tensor([solved[l]["gap"] for l in lams], dtype=torch.float64)
        fb = front_bound(objs, torch.tensor(lams, dtype=torch.float64), gaps)
        delta, nxt = float(fb["delta"]), float(fb["next_lambda"])
        history.append({"k": len(lams), "inserted_lambda": lam_seq[-1], "delta": delta, "next_lambda": nxt})
        if delta <= tau or any(abs(nxt - l) <= 1e-12 for l in lams):
            break
        if len(solved) >= cap:
            hit_cap = True
            break
        _add(nxt)

    lams = sorted(solved)
    nominal_cmp = []
    for l in lams:
        nom = compound_design(F, (l, 1.0 - l, 0.0), tol=1e-10, max_iter=20_000)
        n_d, n_a, _, _ = _eval_robust_obj(F, v, refs, nom["weights"])
        r_d, r_a = solved[l]["psi_D"], solved[l]["psi_A"]
        nominal_cmp.append({
            "lambda": l,
            "nom_psi_D": n_d,
            "nom_psi_A": n_a,
            "loss_D": r_d - n_d,
            "loss_A": r_a - n_a,
            "eff_ratio_D": math.exp(n_d - r_d),
            "eff_ratio_A": math.exp(n_a - r_a),
        })

    wall_s = time.perf_counter() - t0
    final_delta = history[-1]["delta"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "tau": tau,
        "cap": cap,
        "hit_cap": hit_cap,
        "final_delta": final_delta,
        "n_lambdas": len(lams),
        "wall_seconds": wall_s,
        "environment": {
            "cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()),
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
        },
        "lambda_sequence": lam_seq,
        "history": history,
        "front": [solved[l] for l in lams],
        "nominal_scenario1_comparison": nominal_cmp,
    }
    (OUT_DIR / "front.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    max_loss_d = max(c["loss_D"] for c in nominal_cmp)
    max_loss_a = max(c["loss_A"] for c in nominal_cmp)
    min_eff_d = min(c["eff_ratio_D"] for c in nominal_cmp)
    min_eff_a = min(c["eff_ratio_A"] for c in nominal_cmp)
    lines = [
        "# P15 Robust (Maximin) D–A Pareto Front (§264, #1823)",
        "",
        f"- Command: `.venv\\Scripts\\python.exe examples/p15_robust_front.py`",
        f"- Environment: `{payload['environment']['cpu']}`, `{payload['environment']['os']}`, Python `{payload['environment']['python']}`, PyTorch `{payload['environment']['torch']}`, `threads={payload['environment']['threads']}`",
        f"- Wall time: `{wall_s:.2f} s` | Solves: `{len(lams)}` (`tau = {tau:g}`, cap `{cap}`, hit cap: `{hit_cap}`) | Final `delta`: `{final_delta:.6f}`",
        "",
        "| `lambda` | `psi_D` | `psi_A` | `gap` | Active D | Active A | Nom `psi_D` | Nom `psi_A` |",
        "|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for pt, nc in zip(payload["front"], nominal_cmp):
        lines.append(
            f"| {pt['lambda']:.6f} | {pt['psi_D']:.6f} | {pt['psi_A']:.6f} | {pt['gap']:.6f} | "
            f"{pt['active_D']} | {pt['active_A']} | {nc['nom_psi_D']:.6f} | {nc['nom_psi_A']:.6f} |"
        )
    lines.extend([
        "",
        f"Nominal scenario-1 designs lose up to `{max_loss_d:.6f}` in worst-case log D-efficiency (relative efficiency down to `{min_eff_d:.4f}`) and up to `{max_loss_a:.6f}` in worst-case log A-efficiency (relative efficiency down to `{min_eff_a:.4f}`) relative to the robust front at the same `lambda` values.",
        "",
    ])
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Done: n_lambdas={len(lams)} final_delta={final_delta:.6f} hit_cap={hit_cap} wall={wall_s:.2f}s")


if __name__ == "__main__":
    main()
