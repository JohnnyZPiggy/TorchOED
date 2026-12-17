"""Frozen uniform-prior Bhattacharyya-surrogate sweep on random 3-node DAGs (§292, §293, #2055)."""
from __future__ import annotations

import itertools, json, math, pathlib, platform, subprocess, sys, time
import numpy as np, scipy, torch
from scipy import linalg
from torchoed.causal import graph_information_bounds, scm_covariances

ROOT, TARGETS, SIGMA = pathlib.Path(__file__).resolve().parent, [(), (0,), (1,), (2,)], torch.ones(3, dtype=torch.float64)
PERMS = list(itertools.permutations(range(3)))


def is_acyclic(A: np.ndarray) -> bool:
    return bool(np.all(np.linalg.matrix_power((A != 0).astype(int), 3) == 0))


def sample_dag(rng: np.random.Generator) -> np.ndarray:
    order, B = rng.permutation(3), np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        for k in range(j + 1, 3):
            if rng.random() < 0.5:
                B[order[k], order[j]] = rng.standard_normal()
    return B


def list_edits(B: np.ndarray) -> list[tuple[str, int, int]]:
    edits = []
    for c in range(3):
        for p in range(3):
            if c == p:
                continue
            T = B.copy()
            if B[c, p] != 0.0:
                edits.append(("delete", c, p))
                T[c, p], T[p, c] = 0.0, 1.0
                if is_acyclic(T):
                    edits.append(("reverse", c, p))
            else:
                T[c, p] = 1.0
                if is_acyclic(T):
                    edits.append(("add", c, p))
    return edits


def sample_family(seed: int, K: int) -> tuple[list[np.ndarray], list[list[torch.Tensor]], list[str]]:
    rng = np.random.default_rng(seed)
    while True:
        B0 = sample_dag(rng)
        c0_t = scm_covariances(torch.tensor(B0, dtype=torch.float64), TARGETS, SIGMA, s=1.0)
        Bs, covs_t, covs_n, kinds, edits = [B0], [c0_t], [[x.numpy() for x in c0_t]], [], list_edits(B0)
        for _ in range(K - 1):
            for _ in range(64):
                kind, c, p = edits[int(rng.integers(len(edits)))]
                Bi = B0.copy()
                if kind == "delete":
                    Bi[c, p] = 0.0
                elif kind == "reverse":
                    Bi[c, p], Bi[p, c] = 0.0, rng.standard_normal()
                else:
                    Bi[c, p] = rng.standard_normal()
                if any(np.array_equal(Bi != 0.0, prev != 0.0) for prev in Bs):
                    continue
                ci_t = scm_covariances(torch.tensor(Bi, dtype=torch.float64), TARGETS, SIGMA, s=1.0)
                ci = [x.numpy() for x in ci_t]
                if any(all(float(np.max(np.abs(a - b))) < 1e-12 for a, b in zip(ci, prev)) for prev in covs_n):
                    continue
                Bs.append(Bi); covs_t.append(ci_t); covs_n.append(ci); kinds.append(kind)
                break
        if len(Bs) == K:
            return Bs, covs_t, kinds


def dominates(b: np.ndarray, a: np.ndarray) -> bool:
    for arr in (a, 1.0 / a):
        for perm in PERMS:
            if all(min(1.0, float(b[j])) * (1.0 - 1e-12) <= float(arr[perm[j]]) <= max(1.0, float(b[j])) * (1.0 + 1e-12) for j in range(3)):
                return True
    return False


def precompute_unit_ll(covs_n: list[list[np.ndarray]], max_N: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    K = len(covs_n)
    chols = [[linalg.cholesky(S, lower=True) for S in row] for row in covs_n]
    invs = [[linalg.inv(S) for S in row] for row in covs_n]
    lds = [[float(np.linalg.slogdet(S)[1]) for S in row] for row in covs_n]
    out = np.empty((K, 4, max_N, K, draws), dtype=np.float64)
    for g in range(K):
        for t in range(4):
            L = chols[g][t]
            for r in range(max_N):
                y = rng.standard_normal((draws, 3)) @ L.T
                for k in range(K):
                    out[g, t, r, k] = -0.5 * (lds[k][t] + np.einsum("ij,jk,ik->i", y, invs[k][t], y))
    return out


def mc_mi_alloc(unit_ll: np.ndarray, alloc: tuple[int, int, int, int]) -> tuple[float, float]:
    K, draws, h_m, h_v = unit_ll.shape[0], unit_ll.shape[4], 0.0, 0.0
    for g in range(K):
        ll = np.zeros((K, draws), dtype=np.float64)
        for t, cnt in enumerate(alloc):
            for r in range(cnt):
                ll += unit_ll[g, t, r]
        m = np.max(ll, axis=0, keepdims=True)
        lp = ll - (m + np.log(np.sum(np.exp(ll - m), axis=0, keepdims=True)))
        p = np.exp(lp)
        ent = -np.sum(np.where(p > 0.0, p * lp, 0.0), axis=0)
        h_m += float(ent.mean()) / K
        h_v += float(ent.var(ddof=1) / draws) / (K * K)
    return math.log(K) - h_m, math.sqrt(h_v)


def eval_group(K: int, n_fam: int, seed0: int, Ns: list[int], draws: int, mc_seed: int) -> dict:
    rng_mc, prior = np.random.default_rng(mc_seed), torch.full((K,), 1.0 / K, dtype=torch.float64)
    C_K = (K * math.log(K) - K + 1.0) / ((math.sqrt(K) - 1.0) ** 2)
    B_K = 2.0 * C_K / (1.0 + 1.0 / math.sqrt(K))
    c_K = math.log(2.0) if K == 2 else 1.0 / B_K
    allocs_by_N = {N: [a for a in itertools.product(range(N + 1), repeat=4) if sum(a) == N] for N in Ns}
    fams, b_viol, d_viol, p3_err, p5_lo, p5_hi, skipped, d_cert = [], 0, 0, 0.0, 0, 0, 0, 0
    for i in range(n_fam):
        Bs, covs_t, kinds = sample_family(seed0 + i, K)
        covs_n = [[x.numpy() for x in row] for row in covs_t]
        eigs, rho_T = {}, np.ones((K, K, 4), dtype=np.float64)
        for k in range(K):
            for l in range(k + 1, K):
                for t in range(4):
                    lam = linalg.eigh(covs_n[l][t], covs_n[k][t], eigvals_only=True)
                    if K == 2:
                        eigs[t] = lam
                    rho_T[k, l, t] = rho_T[l, k, t] = float(np.prod(np.sqrt(2.0 * np.sqrt(lam) / (1.0 + lam))))
        unit_ll, per_N = precompute_unit_ll(covs_n, max(Ns), draws, rng_mc), {}
        for N in Ns:
            allocs, Ls, Is, SEs = allocs_by_N[N], [], [], []
            for a in allocs:
                L_v = float(graph_information_bounds(covs_t, prior, torch.tensor(a, dtype=torch.float64))["lower"])
                I_v, se = mc_mi_alloc(unit_ll, a)
                Ls.append(L_v); Is.append(I_v); SEs.append(se)
                rm = np.prod(rho_T ** np.array(a, dtype=np.float64)[None, None, :], axis=2)
                np.fill_diagonal(rm, 1.0)
                rv = rm.mean(axis=1)
                p3_err = max(p3_err, abs(L_v - float(-np.log(rv).mean())))
                if K >= 3:
                    sv = float((1.0 - rv).mean())
                    p5_lo += int(L_v > I_v + 3.0 * se)
                    p5_hi += int(I_v > min(math.log(K), math.log1p(2.0 * K * sv), B_K * sv) + 3.0 * se)
            n_L_idx = [j for j, v in enumerate(Ls) if v >= max(Ls) - 1e-12]
            star = int(np.argmax(Is))
            I_s, se_s = Is[star], SEs[star]
            if I_s <= 1e-8:
                skipped += 1; continue
            wj = min(n_L_idx, key=lambda j: Is[j])
            I_L, se_L = Is[wj], SEs[wj]
            ratio = I_L / I_s
            se_r = math.sqrt((se_L / I_s) ** 2 + (I_L * se_s / (I_s ** 2)) ** 2)
            diff2 = (I_s - I_L) > 2.0 * math.sqrt(se_L ** 2 + se_s ** 2)
            b_viol += int(ratio < c_K - 3.0 * se_r)
            cert = None
            if K == 2 and N == 1:
                cert = all(all(dominates(eigs[allocs[si].index(1)], eigs[ti]) for ti in range(4) if ti != allocs[si].index(1)) for si in n_L_idx)
                d_cert += int(cert)
                d_viol += int(cert and (I_L < I_s - 3.0 * math.sqrt(se_L ** 2 + se_s ** 2)))
            per_N[str(N)] = {"ratio": ratio, "se_ratio": se_r, "I_L": I_L, "se_L": se_L, "I_star": I_s, "se_star": se_s,
                             "n_L": [list(allocs[j]) for j in n_L_idx], "n_star": list(allocs[star]), "diff_gt_2se": diff2, "certified": cert}
        fams.append({"seed": seed0 + i, "edits": kinds, "B": [b.tolist() for b in Bs], "per_N": per_N})
    stats = {str(N): {
        "count": len(rs := [f["per_N"][str(N)] for f in fams if str(N) in f["per_N"]]),
        "min": float(min(r["ratio"] for r in rs)), "q01": float(np.quantile([r["ratio"] for r in rs], 0.01)),
        "median": float(np.median([r["ratio"] for r in rs])),
        "frac_lt_099_gt2se": float(np.mean([(r["ratio"] < 0.99) and r["diff_gt_2se"] for r in rs])),
        "frac_diff_gt2se": float(np.mean([r["diff_gt_2se"] for r in rs])),
    } for N in Ns}
    return {"K": K, "c_K": c_K, "B_K": B_K, "skipped": skipped, "bound_viol": b_viol, "diag_viol": d_viol,
            "diag_cert_frac": (d_cert / n_fam if K == 2 else None), "p3_max_err": p3_err,
            "p5_lo_viol": p5_lo, "p5_hi_viol": p5_hi, "stats": stats, "families": fams}


def main() -> None:
    t0 = time.perf_counter()
    g2, g3, g4 = eval_group(2, 200, 2048, [1, 2, 3], 200_000, 2048), eval_group(3, 100, 2056, [1, 2], 50_000, 2056), eval_group(4, 50, 2056, [1, 2], 50_000, 2056)
    wall = time.perf_counter() - t0
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    preds = {
        "P1": "HIT" if g2["bound_viol"] == 0 else "MISS", "P2": "HIT" if g2["diag_viol"] == 0 else "MISS",
        "P3": "HIT" if g2["p3_max_err"] <= 1e-10 else "MISS",
        "P4": "HIT" if (g3["bound_viol"] + g4["bound_viol"] == 0) else "MISS",
        "P5": "HIT" if (g3["p5_lo_viol"] + g3["p5_hi_viol"] + g4["p5_lo_viol"] + g4["p5_hi_viol"] == 0) else "MISS",
    }
    res = {"cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
           "scipy": scipy.__version__, "head_sha": sha, "argv": sys.argv, "wall_seconds": wall, "predictions": preds,
           "seeds": {"K2_fam": "2048..2247", "K2_mc": 2048, "K3_fam": "2056..2155", "K4_fam": "2056..2105", "K34_mc": 2056},
           "K2": g2, "K3": g3, "K4": g4}
    (ROOT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    w = min(((f, N, f["per_N"][str(N)]) for f in g2["families"] for N in (1, 2, 3) if str(N) in f["per_N"]), key=lambda x: x[2]["ratio"])
    lines = [
        "# S RQ2 / P16: Uniform-Prior Surrogate-Loss Sweep (§292, §293, #2055)",
        f"CPU `{res['cpu']}`, Python {res['python']}, torch {res['torch']}, wall {wall:.1f} s; K=2 diag certified {g2['diag_cert_frac']:.1%}, skipped {g2['skipped']}.",
        "| K=2 N | min | 1 % | median | frac < 0.99 (>2 SE) |", "|---|---|---|---|---|",
    ] + [f"| {N} | {g2['stats'][str(N)]['min']:.4f} | {g2['stats'][str(N)]['q01']:.4f} | {g2['stats'][str(N)]['median']:.4f} | {g2['stats'][str(N)]['frac_lt_099_gt2se']:.3f} |" for N in (1, 2, 3)] + [
        f"Worst K=2: seed {w[0]['seed']}, N={w[1]}, edit={w[0]['edits'][0]}, ratio={w[2]['ratio']:.4f}, n_L={w[2]['n_L']}, n*={w[2]['n_star']}; B_A={[[round(x,3) for x in r] for r in w[0]['B'][0]]}, B_B={[[round(x,3) for x in r] for r in w[0]['B'][1]]}.",
        "| K, N | min | 1 % | median | frac I(n_L)<I* (>2 SE) |", "|---|---|---|---|---|",
    ] + [f"| K={g['K']}, N={N} | {g['stats'][str(N)]['min']:.4f} | {g['stats'][str(N)]['q01']:.4f} | {g['stats'][str(N)]['median']:.4f} | {g['stats'][str(N)]['frac_diff_gt2se']:.3f} |" for g in (g3, g4) for N in (1, 2)] + [
        f"**Predictions ({sum(v == 'HIT' for v in preds.values())}/5 HIT):** "
        f"P1 {preds['P1']} ({g2['bound_viol']} K=2 rows < log 2 - 3 SE_ratio); P2 {preds['P2']} ({g2['diag_viol']} certified K=2 N=1 violations); "
        f"P3 {preds['P3']} (max |L - L_eig| = {g2['p3_max_err']:.2e}); P4 {preds['P4']} ({g3['bound_viol'] + g4['bound_viol']} K=3/4 rows < c_K - 3 SE_ratio); "
        f"P5 {preds['P5']} ({g3['p5_lo_viol'] + g4['p5_lo_viol']} lower, {g3['p5_hi_viol'] + g4['p5_hi_viol']} upper §293 violations).",
    ]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {wall:.1f}s | {preds} | summary lines={len(lines)}")


if __name__ == "__main__":
    main()
