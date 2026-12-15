"""Certified adaptive D-E Pareto front on 21-point quadratic design (P15 W90, §266)."""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import subprocess
import time

import torch

from torchoed.solvers.compound import compound_e_design, front_bound


def _quad21() -> torch.Tensor:
    x = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("reports/p15-de-front"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    F = _quad21()
    tau, max_solves = 1e-3, 25
    tol = tau / 2.0
    solved: dict[float, dict] = {}
    s_seq: list[float] = []
    history: list[dict] = []

    def _add(s: float) -> None:
        res = compound_e_design(F, (1.0 - s, 0.0, s), tol=tol, max_iter=20_000)
        ell_d, _, ell_e = res["objectives"]
        if s == 0.0:
            evals = torch.linalg.eigvalsh(0.5 * (res["information"] + res["information"].T))
            ell_e = float(torch.log(evals[0]).item())
        solved[s] = {
            "s": float(s), "ell_D": float(ell_d), "ell_E": float(ell_e),
            "gap": float(res["gap"]), "multiplicity": int(res["multiplicity"]),
            "iterations": int(res["iterations"]), "certified": bool(res["certified"]),
            "weights": [float(v) for v in res["weights"].tolist()],
        }
        s_seq.append(float(s))

    _add(0.0)
    _add(1.0)
    while True:
        s_sorted = sorted(solved)
        objs = torch.tensor([[solved[s]["ell_E"], solved[s]["ell_D"]] for s in s_sorted], dtype=torch.float64)
        gaps = torch.tensor([max(0.0, solved[s]["gap"]) for s in s_sorted], dtype=torch.float64)
        fb = front_bound(objs, torch.tensor(s_sorted, dtype=torch.float64), gaps)
        delta, nxt = float(fb["delta"]), float(fb["next_lambda"])
        history.append({"k": len(s_sorted), "inserted_s": s_seq[-1], "delta": delta, "next_s": nxt})
        if delta <= tau or len(s_sorted) >= max_solves or any(abs(nxt - s) <= 1e-12 for s in s_sorted):
            break
        _add(nxt)

    wall_s = time.perf_counter() - t0
    pts = [solved[s] for s in sorted(solved)]
    final_delta = history[-1]["delta"]
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    front = {
        "tau": tau, "solve_tol": tol, "final_delta": final_delta,
        "s_sequence": s_seq, "delta_history": history, "points": pts,
    }
    (args.out / "front.json").write_text(json.dumps(front, indent=2) + "\n", encoding="utf-8")

    mult_gt1 = [pt["s"] for pt in pts if pt["multiplicity"] > 1]
    mult_note = (
        f"Multiplicity r > 1 occurred at s = {', '.join(f'{s:.6f}' for s in mult_gt1)}."
        if mult_gt1 else "Multiplicity r > 1 did not occur at any solved point (all s > 0 had r = 1)."
    )
    lines = [
        "# P15 W90 — Certified Adaptive D–E Pareto Front (§266)", "",
        f"- **Environment:** CPU `{platform.processor()}`, Python `{platform.python_version()}`, PyTorch `{torch.__version__}`, threads `{torch.get_num_threads()}`, commit `{sha}`",
        "- **Command:** `python examples/p15_de_front.py --out reports/p15-de-front`",
        f"- **Wall time:** `{wall_s:.2f} s`",
        f"- **Final §260 front distance:** `δ = {final_delta:.3e}` (`{len(pts)}` solves, target `τ = {tau:.0e}`)", "",
        "| s | ℓ_D | ℓ_E | gap | r |",
        "|---:|---:|---:|---:|---:|",
        *[f"| {pt['s']:.6f} | {pt['ell_D']:.8f} | {pt['ell_E']:.8f} | {pt['gap']:.2e} | {pt['multiplicity']} |" for pt in pts],
        "", mult_note,
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
