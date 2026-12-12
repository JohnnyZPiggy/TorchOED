"""Rescore population_design against PopED 0.7.0 reduced-FO FIMs (#1629)."""

from __future__ import annotations

import json
import pathlib
import platform
import sys
import time

import torch

from torchoed import population_design, population_fim


def onecomp_model(t: torch.Tensor, beta: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cl = beta[0] * torch.exp(b[0])
    v = beta[1] * torch.exp(b[1])
    return (1.0 / v) * torch.exp(-(cl / v) * t)


def main(poped_json: str) -> None:
    poped = json.loads(pathlib.Path(poped_json).read_text(encoding="utf-8"))
    T = torch.tensor(poped["time_grid"], dtype=torch.float64)
    beta = torch.tensor([1.0, 1.0], dtype=torch.float64)
    omega2 = torch.tensor([0.1, 0.1], dtype=torch.float64)

    t0 = time.perf_counter()
    res = population_design(onecomp_model, T, 3, beta, omega2, sigma_add2=0.01, reduced=True)
    wall_s = time.perf_counter() - t0

    schedules = res["schedules"]
    weights = res["weights"]
    assert len(poped["schedules"]) == int(schedules.shape[0])

    poped_fims = []
    max_rel_fim_diff = 0.0
    single_logdets = []
    for g, entry in enumerate(poped["schedules"]):
        xt_p = torch.tensor(entry["xt"], dtype=torch.float64)
        assert torch.allclose(xt_p, schedules[g]), f"schedule mismatch at {g}"
        I_pop = torch.tensor(entry["fim"], dtype=torch.float64)
        I_toe = population_fim(onecomp_model, xt_p, beta, omega2, sigma_add2=0.01, reduced=True)
        rel = float((I_pop - I_toe).abs().max() / I_pop.abs().max())
        if rel > max_rel_fim_diff:
            max_rel_fim_diff = rel
        poped_fims.append(I_pop)
        single_logdets.append(float(torch.linalg.slogdet(I_pop).logabsdet))

    I_stack = torch.stack(poped_fims, dim=0)
    p = int(I_stack.shape[-1])
    M_pop = (weights[:, None, None] * I_stack).sum(dim=0)
    logdet_pop = float(torch.linalg.slogdet(M_pop).logabsdet)
    M_inv = torch.linalg.inv(M_pop)
    traces = torch.einsum("ij,gji->g", M_inv, I_stack)
    eq_gap = float(traces.max().item()) - p

    best_idx = int(torch.tensor(single_logdets).argmax().item())
    best_single_logdet = single_logdets[best_idx]
    best_single_xt = poped["schedules"][best_idx]["xt"]

    if logdet_pop < best_single_logdet - 1e-6:
        verdict = "FAIL (bug)"
    elif eq_gap <= 1e-5 * p and logdet_pop >= best_single_logdet - 1e-9:
        verdict = "MATCH"
    else:
        verdict = "NO MATCH"

    opt_xt = sorted(poped["poped_optim"]["xt"]) if poped["poped_optim"]["ok"] else None
    poped_optim_equals_best_single = (
        "YES" if opt_xt is not None and opt_xt == sorted(best_single_xt) else "NO"
    )

    supp_idx = (weights > 1e-8).nonzero().flatten().tolist()
    support_design = [
        {"index": i, "xt": poped["schedules"][i]["xt"], "weight": float(weights[i])}
        for i in supp_idx
    ]

    out = {
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "platform": platform.platform(),
            "r_version": poped["r_version"],
            "poped_version": poped["poped_version"],
            "r_oracle_run_id": poped["run_id"],
        },
        "torchoed": {
            "value": float(res["value"]),
            "efficiency_bound": float(res["efficiency_bound"]),
            "iterations": int(res["iterations"]),
            "wall_s": wall_s,
            "n_schedules": int(schedules.shape[0]),
            "support": support_design,
        },
        "poped_rescore": {
            "p": p,
            "logdet_M_poped": logdet_pop,
            "max_tr_Minv_Ig_minus_p": eq_gap,
            "max_rel_fim_diff": max_rel_fim_diff,
            "best_single_index": best_idx,
            "best_single_xt": best_single_xt,
            "best_single_logdet": best_single_logdet,
            "poped_optim": poped["poped_optim"],
            "poped_optim_equals_best_single": poped_optim_equals_best_single,
            "verdict": verdict,
        },
    }
    out_path = pathlib.Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["poped_rescore"], indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
