"""Frozen linear-Gaussian Bhattacharyya-surrogate reversal run (§290, Issue #2047)."""
from __future__ import annotations

import json, math, pathlib, platform, subprocess, sys, time
import numpy as np, scipy, torch
from scipy import integrate, linalg
from torchoed.causal import graph_allocation, graph_information_bounds

ROOT, SEED, N_DRAWS = pathlib.Path(__file__).resolve().parent, 2039, 1_000_000
PS, NS = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5], [1, 2, 3]
QUAD_PTS = (1e-4, 1e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 6.0)
SIGMA = [
    [np.array([[100.0, 0.0], [0.0, 1.0]]), np.array([[100.0, 0.0], [0.0, 1.0]])],
    [np.array([[0.01, 0.01], [0.01, 1.01]]), np.array([[100.0, 100.0], [100.0, 101.0]])],
]
COVS = [[torch.tensor(S, dtype=torch.float64) for S in row] for row in SIGMA]


def h_bin(p: float) -> float:
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


def quad_mi_n1(target: int, p: float) -> float:
    lam = linalg.eigh(SIGMA[1][target], SIGMA[0][target], eigvals_only=True)
    c, a, norm = -0.5 * float(np.log(lam).sum()), math.log(p / (1.0 - p)), math.sqrt(2.0 / math.pi)
    c_s, c_t = 0.5 * (1.0 - 1.0 / lam), 0.5 * (lam - 1.0)

    def exp_sp(sign: float, coef: np.ndarray) -> float:
        def inner(z0: float) -> float:
            b0 = sign * (a + c) + sign * coef[0] * z0 * z0
            v, _ = integrate.quad(
                lambda z1: np.logaddexp(0.0, b0 + sign * coef[1] * z1 * z1) * norm * math.exp(-0.5 * z1 * z1),
                0.0, 12.0, points=QUAD_PTS, epsabs=1e-16, epsrel=1e-10, limit=200,
            )
            return v * norm * math.exp(-0.5 * z0 * z0)

        return float(integrate.quad(inner, 0.0, 12.0, points=QUAD_PTS, epsabs=1e-16, epsrel=1e-10, limit=200)[0])

    return h_bin(p) - ((1.0 - p) * exp_sp(1.0, c_s) + p * exp_sp(-1.0, c_t))


def sample_llr(n0: int, n1: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    chols = [[linalg.cholesky(S, lower=True) for S in row] for row in SIGMA]
    invs = [[linalg.inv(S) for S in row] for row in SIGMA]
    lds = [[float(np.linalg.slogdet(S)[1]) for S in row] for row in SIGMA]

    def draw(k: int) -> np.ndarray:
        llr = np.zeros(N_DRAWS, dtype=np.float64)
        for t, cnt in ((0, n0), (1, n1)):
            d_ld, d_inv, L = -0.5 * (lds[1][t] - lds[0][t]), -0.5 * (invs[1][t] - invs[0][t]), chols[k][t]
            for _ in range(cnt):
                y = rng.standard_normal((N_DRAWS, 2)) @ L.T
                llr += d_ld + np.einsum("ij,jk,ik->i", y, d_inv, y)
        return llr

    return draw(0), draw(1)


def mc_mi(llr_a: np.ndarray, llr_b: np.ndarray, p: float) -> tuple[float, float]:
    a = math.log(p / (1.0 - p))

    def cond(llr: np.ndarray) -> tuple[float, float]:
        u = a + llr
        sp_p, sp_n = np.logaddexp(0.0, u), np.logaddexp(0.0, -u)
        q0, q1 = np.exp(-sp_p), np.exp(-sp_n)
        ent = np.where(q0 > 0.0, q0 * sp_p, 0.0) + np.where(q1 > 0.0, q1 * sp_n, 0.0)
        return float(ent.mean()), float(ent.var(ddof=1) / len(ent))

    m_a, v_a = cond(llr_a)
    m_b, v_b = cond(llr_b)
    return h_bin(p) - ((1.0 - p) * m_a + p * m_b), math.sqrt((1.0 - p) ** 2 * v_a + p ** 2 * v_b)


def main() -> None:
    t0, rng = time.perf_counter(), np.random.default_rng(SEED)
    allocs = [(n0, n - n0) for n in NS for n0 in range(n, -1, -1)]
    llrs = {a: sample_llr(a[0], a[1], rng) for a in allocs}

    p1 = 1e-5
    prior1 = torch.tensor([1.0 - p1, p1], dtype=torch.float64)
    w1 = [float(x) for x in graph_allocation(COVS, prior1, 1.0)["weights"]]
    f1 = {"prior_p": p1, "N": 1, "graph_allocation_weights": w1, "targets": {}}
    for idx, name in ((0, "empty"), (1, "do_X")):
        cnt = torch.tensor([1.0 - idx, float(idx)], dtype=torch.float64)
        L_val = float(graph_information_bounds(COVS, prior1, cnt)["lower"])
        iq, (im, se) = quad_mi_n1(idx, p1), mc_mi(*llrs[(1 - idx, idx)], p1)
        f1["targets"][name] = {"L": L_val, "I_quad": iq, "I_mc": im, "I_mc_se": se}
    f1["ratio_quad"] = f1["targets"]["empty"]["I_quad"] / f1["targets"]["do_X"]["I_quad"]

    f2 = []
    for p in PS:
        prior = torch.tensor([1.0 - p, p], dtype=torch.float64)
        for n in NS:
            rows = []
            for n0 in range(n, -1, -1):
                n1 = n - n0
                L_val = float(graph_information_bounds(COVS, prior, torch.tensor([float(n0), float(n1)], dtype=torch.float64))["lower"])
                im, se = mc_mi(*llrs[(n0, n1)], p)
                rows.append({"alloc": [n0, n1], "L": L_val, "I_mc": im, "I_mc_se": se})
            bL, bI = max(rows, key=lambda r: r["L"]), max(rows, key=lambda r: r["I_mc"])
            f2.append({
                "p": p, "N": n, "n_L": bL["alloc"], "n_star": bI["alloc"], "ratio": bL["I_mc"] / bI["I_mc"],
                "I_n_L": bL["I_mc"], "I_n_L_se": bL["I_mc_se"], "I_star": bI["I_mc"], "I_star_se": bI["I_mc_se"],
                "reversal_gt_2se": bool(bL["alloc"] != bI["alloc"] and (bI["I_mc"] - bL["I_mc"]) > 2.0 * math.hypot(bI["I_mc_se"], bL["I_mc_se"])),
                "allocations": rows,
            })

    rhos = [float((linalg.det(SIGMA[0][t]) * linalg.det(SIGMA[1][t])) ** 0.25 / linalg.det(0.5 * (SIGMA[0][t] + SIGMA[1][t])) ** 0.5) for t in (0, 1)]
    rho_min = min(rhos)
    n0_thr = max(1, math.ceil(math.log(2.0 ** (1.0 / 20.0) - 1.0) / math.log(rho_min)))
    f3_rows = []
    for rec in [r for r in f2 if r["p"] == 0.5]:
        n, lb, lhs = rec["N"], math.log(2.0) - 2.0 * math.log(1.0 + rho_min ** rec["N"]), rec["I_n_L"] - 3.0 * rec["I_n_L_se"]
        f3_rows.append({"N": n, "I_n_L_mc": rec["I_n_L"], "I_n_L_se": rec["I_n_L_se"], "mc_minus_3se": lhs, "bound": lb, "ok": bool(lhs >= lb)})
    f3 = {"rhos": {"empty": rhos[0], "do_X": rhos[1]}, "rho_min": rho_min, "N_0": n0_thr, "rows": f3_rows, "violations": sum(not r["ok"] for r in f3_rows)}

    te, tx = f1["targets"]["empty"], f1["targets"]["do_X"]
    preds = {
        "P1": "HIT" if (abs(te["L"] - 2.8174e-5) / 2.8174e-5 <= 1e-4 and abs(tx["L"] - 2.4329e-5) / 2.4329e-5 <= 1e-4 and w1[0] >= 1.0 - 1e-6) else "MISS",
        "P2": "HIT" if (abs(te["I_quad"] - 4.10987e-5) <= 1e-9 and abs(tx["I_quad"] - 9.05641e-5) <= 1e-9 and f1["ratio_quad"] <= 0.46) else "MISS",
        "P3": "HIT" if (abs(te["I_mc"] - te["I_quad"]) <= 4.0 * te["I_mc_se"] and abs(tx["I_mc"] - tx["I_quad"]) <= 4.0 * tx["I_mc_se"]) else "MISS",
        "P4": "HIT" if f3["violations"] == 0 else "MISS",
    }
    out = {
        "meta": {"cpu": platform.processor(), "python": platform.python_version(), "torch": torch.__version__,
                 "numpy": np.__version__, "scipy": scipy.__version__,
                 "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 "argv": sys.argv, "seed": SEED, "n_draws_per_graph": N_DRAWS, "wall_s": round(time.perf_counter() - t0, 3)},
        "F1": f1, "F2": f2, "F3": f3, "predictions": preds,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wall_s": out["meta"]["wall_s"], "predictions": preds, "F1": f1, "F3": f3}, indent=2))


if __name__ == "__main__":
    main()
