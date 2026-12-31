"""P8 / L04 probe: §341 and §346 safe screening on sparse relaxed optimum S4 (#2583)."""
from __future__ import annotations

import importlib.util
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

ROOT = Path(__file__).resolve().parents[2]


def load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2553 = load_mod("p2553_probe", "reports/p8-l04-gap-safe-screening/probe.py")
    p2569 = load_mod("p2569_probe", "reports/p8-l04-pairwise-screening/probe.py")

    g = torch.Generator().manual_seed(4043)
    G = torch.randn(50, 300, generator=g, dtype=torch.float64)
    sc = torch.logspace(0, -1, 300, dtype=torch.float64)[torch.randperm(300, generator=g)]
    U = G * sc
    k, sigma = 10, 1.0
    K = U.T @ U

    w_star = sensor_placement(K, k, sigma=sigma, tol=1e-10)["weights"]
    _, psi_star, _, gap_star = p2553.dense_eval(U, w_star, k, sigma)
    Z_star = w_star <= 1e-6
    O_star = w_star >= 1.0 - 1e-6
    n_Z_star, n_O_star = int(Z_star.sum()), int(O_star.sum())

    rows, o1_fail, o2_fail, max_gap_diff = [], None, None, 0.0
    for tol in p2553.ITER_TOLS:
        w_t = sensor_placement(K, k, sigma=sigma, tol=tol)["weights"]
        A, psi_t, _, g_fw_exact = p2553.dense_eval(U, w_t, k, sigma)
        exact_gap = psi_star - psi_t
        Gamma = U.T @ torch.linalg.solve(A, U)
        g_diag = Gamma.diag()
        for ctol in p2553.CG_TOLS:
            tcg = time.perf_counter()
            X, AX, E, G_bar, gl, gu, cg_it = p2569.cg_solve_gap(U, w_t, k, sigma, ctol)
            t_cg = round(time.perf_counter() - tcg, 6)

            r_lib = sensor_gap_bound(U, w_t, k, sigma=sigma, cg_tol=ctol)
            max_gap_diff = max(max_gap_diff, abs(G_bar - float(r_lib["gap"])))
            Z341, O341, _, _ = p2553.screen_341(G_bar, gl, gu, k)

            ta = time.perf_counter()
            ZA, OA = p2569.pairwise_from_box(g_diag, g_diag, Gamma, Gamma, G_bar, k)
            t_a = round(time.perf_counter() - ta, 6)

            tb = time.perf_counter()
            C = U.T @ X + X.T @ U - X.T @ AX
            en = E.norm(dim=0)
            c_diag, outer_e = C.diag(), en[:, None] * en[None, :]
            ZB, OB = p2569.pairwise_from_box(c_diag, c_diag + en.square(), C - outer_e, C + outer_e, G_bar, k)
            t_b = round(time.perf_counter() - tb, 6)

            for lbl, zm, om in (("341", Z341, O341), ("A", ZA, OA), ("B", ZB, OB)):
                if (bool((w_star[zm] > 1e-6).any()) or bool((w_star[om] < 1.0 - 1e-6).any())) and o1_fail is None:
                    o1_fail = {"tol": tol, "cg_tol": ctol, "rule": lbl}
            if (
                bool((Z341 & ~ZA).any())
                or bool((O341 & ~OA).any())
                or bool((ZB & ~ZA).any())
                or bool((OB & ~OA).any())
            ) and o2_fail is None:
                o2_fail = {"tol": tol, "cg_tol": ctol}

            nZ341, nO341 = int(Z341.sum()), int(O341.sum())
            nZA, nOA = int(ZA.sum()), int(OA.sum())
            nZB, nOB = int(ZB.sum()), int(OB.sum())
            rows.append({
                "tol": tol,
                "cg_tol": ctol,
                "G_bar": G_bar,
                "exact_gap": exact_gap,
                "G_fw_exact": g_fw_exact,
                "cg_iters": cg_it,
                "wall_cg_s": t_cg,
                "nZ_341": nZ341,
                "nO_341": nO341,
                "frac_Z_341": int((Z341 & Z_star).sum()) / n_Z_star if n_Z_star else 0.0,
                "nZ_A": nZA,
                "nO_A": nOA,
                "frac_Z_A": int((ZA & Z_star).sum()) / n_Z_star if n_Z_star else 0.0,
                "wall_A_s": t_a,
                "nZ_B": nZB,
                "nO_B": nOB,
                "frac_Z_B": int((ZB & Z_star).sum()) / n_Z_star if n_Z_star else 0.0,
                "wall_B_s": t_b,
                "diff_B_minus_341": (nZB + nOB) - (nZ341 + nO341),
            })

    best_B = max(rows, key=lambda r: (r["frac_Z_B"], r["nZ_B"] + r["nO_B"]))
    best_add_row = max(rows, key=lambda r: r["diff_B_minus_341"])
    o_ok = (o1_fail is None) and (o2_fail is None)
    if not o_ok:
        decision, sub_label = "FAIL", None
    elif best_B["frac_Z_B"] >= 0.5:
        decision = "SPARSE-GO"
        sub_label = "PAIRWISE-ADDS" if best_add_row["diff_B_minus_341"] >= 30 else "PER-COLUMN-SUFFICES"
    else:
        decision, sub_label = "SPARSE-NO-GO", None

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha,
        "host": host,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seed": 4043,
        "instance": {"name": "S4", "n": 50, "m": 300, "k": k, "sigma": sigma, "n_Z_star": n_Z_star, "n_O_star": n_O_star,
                     "psi_star": psi_star, "gap_star": gap_star},
        "max_gap_diff_vs_lib": max_gap_diff,
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2_fail is None, "O2_fail": o2_fail},
        "best_B": {"tol": best_B["tol"], "cg_tol": best_B["cg_tol"], "nZ_B": best_B["nZ_B"], "nO_B": best_B["nO_B"],
                   "frac_Z_B": best_B["frac_Z_B"]},
        "best_add_B_minus_341": {"tol": best_add_row["tol"], "cg_tol": best_add_row["cg_tol"],
                                 "diff": best_add_row["diff_B_minus_341"]},
        "decision": decision,
        "sub_label": sub_label,
        "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done decision={decision} sub={sub_label} |Z*|={n_Z_star} |O*|={n_O_star} "
        f"best_B={best_B['nZ_B']}/{n_Z_star} ({best_B['frac_Z_B']:.3f}) best_add={best_add_row['diff_B_minus_341']} "
        f"O1={o1_fail is None} O2={o2_fail is None} gap_diff={max_gap_diff:.2e} "
        f"wall={out['wall_sec']}s cpu={out['cpu_sec']}s"
    )


if __name__ == "__main__":
    main()
