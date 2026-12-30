"""P8 / L05 research probe: paired common-probe log-det difference certificates for design regret."""
from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import scipy
import scipy.stats
import torch

DELTA, EPS_LIST, N_CAND, K_SEL, R_REPS, S_CAP = 0.05, (0.5, 0.1), 50, 8, 2000, 20000


def cp_ci(k: int, n: int) -> list[float]:
    lo = 0.0 if k == 0 else float(scipy.stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy.stats.beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def make_case(name: str):
    if name == "B1":
        U = torch.randn(80, 50, generator=torch.Generator().manual_seed(5051), dtype=torch.float64).T
        sigma, seed0 = 0.1 ** 0.5, 5052
    else:
        G = torch.randn(80, 50, generator=torch.Generator().manual_seed(5053), dtype=torch.float64)
        U = torch.logspace(0, -4, 50, dtype=torch.float64).sqrt().unsqueeze(1) * G.T
        sigma, seed0 = 1e-3 ** 0.5, 5054
    ws = []
    for j in range(N_CAND):
        w = torch.zeros(80, dtype=torch.float64)
        w[torch.rand(80, generator=torch.Generator().manual_seed(seed0 + j)).topk(K_SEL).indices] = 1.0
        ws.append(w)
    return U, ws, sigma


def make_family(name: str):
    base = name[:2]
    U, ws, sigma = make_case(base)
    if not name.endswith("s"):
        return U, ws, sigma
    w0 = ws[0]
    seed_base = 7000 if base == "B1" else 7100
    sel_idx = torch.nonzero(w0).flatten()
    unsel_idx = torch.nonzero(w0 == 0).flatten()
    out_ws = [w0]
    for j in range(1, N_CAND):
        g = torch.Generator().manual_seed(seed_base + j)
        out = sel_idx[torch.randint(8, (1,), generator=g)]
        inn = unsel_idx[torch.randint(72, (1,), generator=g)]
        wj = w0.clone()
        wj[out] = 0.0
        wj[inn] = 1.0
        out_ws.append(wj)
    return U, out_ws, sigma


def small_side_diff_frob(U: torch.Tensor, wj: torch.Tensor, w0: torch.Tensor, inv_s2: float) -> float:
    d = wj - w0
    idx = torch.nonzero(d != 0).flatten()
    if idx.numel() == 0:
        return 0.0
    Us = U[:, idx]
    ds = d[idx]
    G = Us.T @ Us
    val = (inv_s2 * inv_s2) * float((G.square() * (ds[:, None] * ds[None, :])).sum())
    return math.sqrt(max(val, 0.0))


def run_family(name: str, fam_idx: int):
    U, ws, sigma = make_family(name)
    n, inv_s2 = U.shape[0], 1.0 / (sigma * sigma)
    col_n2 = U.square().sum(dim=0)

    A_list = []
    T_exact = torch.empty(N_CAND, dtype=torch.float64)
    A_frob2 = torch.empty(N_CAND, dtype=torch.float64)
    A_off2 = torch.empty(N_CAND, dtype=torch.float64)
    lam_list = []
    for j, w in enumerate(ws):
        H = inv_s2 * (U @ (w.unsqueeze(1) * U.T))
        ev, V = torch.linalg.eigh(H)
        lv = torch.log1p(ev.clamp_min(0.0))
        A = (V * lv.unsqueeze(0)) @ V.T
        A_list.append(A)
        T_exact[j] = float(lv.sum())
        f2 = float(lv.square().sum())
        A_frob2[j] = f2
        A_off2[j] = max(0.0, f2 - float(A.diagonal().square().sum()))
        lam_list.append(float(inv_s2 * (w * col_n2).sum()))

    A_stack = torch.stack(A_list, dim=0)  # (N, n, n)
    A0 = A_stack[0]
    D_exact = T_exact - T_exact[0]

    Delta_frob2 = torch.empty(N_CAND - 1, dtype=torch.float64)
    Delta_off2 = torch.empty(N_CAND - 1, dtype=torch.float64)
    S_surr = torch.empty(N_CAND - 1, dtype=torch.float64)
    max_f2_viol = -float("inf")
    for j in range(1, N_CAND):
        Del = A_stack[j] - A0
        df2 = float(Del.square().sum())
        Delta_frob2[j - 1] = df2
        Delta_off2[j - 1] = max(0.0, df2 - float(Del.diagonal().square().sum()))
        sj = small_side_diff_frob(U, ws[j], ws[0], inv_s2)
        S_surr[j - 1] = sj
        viol = math.sqrt(df2) - sj
        if viol > max_f2_viol:
            max_f2_viol = viol
        if math.sqrt(df2) > sj + 1e-10:
            raise AssertionError(f"O3 FAIL on {name} j={j}: ||Delta||_F={math.sqrt(df2)} > S_j={sj}")

    # O2: variance formula F1 vs 10^5 Rademacher draws for j=1
    Del1 = A_stack[1] - A0
    var_theory = 2.0 * float(Delta_off2[0])
    g_o2 = torch.Generator().manual_seed(9000 + fam_idx)
    vals = []
    for _ in range(10):
        Z = torch.randint(0, 2, (n, 10000), generator=g_o2, dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        vals.append((Z * (Del1 @ Z)).sum(dim=0))
    q_o2 = torch.cat(vals)
    var_emp = float(q_o2.var(unbiased=True))
    o2_rel_err = abs(var_emp - var_theory) / max(var_theory, 1e-30)

    A_flat = A_stack.reshape(N_CAND, n * n)
    T_max = float(T_exact.max())
    max_A_frob2 = float(A_frob2.max())
    max_D_frob2 = float(Delta_frob2.max())
    max_S2 = float(S_surr.square().max())

    by_eps = {}
    for eps in EPS_LIST:
        s_union_cheb = math.ceil(8.0 * N_CAND * max_A_frob2 / (DELTA * eps * eps))
        eta = eps / (2.0 * T_max)
        s_bern_all = []
        for Lam in lam_list:
            b0 = math.log1p(Lam)
            t0 = Lam * (b0 / Lam)
            r_hat = min(1.0, b0 / t0)
            s_bern_all.append(max(1, math.ceil((16.0 + 4.0 * eta) * r_hat * math.log(2.0 * N_CAND / DELTA) / (eta * eta))))
        s_union_bern = max(s_bern_all)
        s_pair_oracle = math.ceil(8.0 * (N_CAND - 1) * max_D_frob2 / (DELTA * eps * eps))
        s_pair_surr = math.ceil(8.0 * (N_CAND - 1) * max_S2 / (DELTA * eps * eps))
        rho = s_pair_surr / min(s_union_cheb, s_union_bern)

        s_run = min(s_pair_surr, S_CAP)
        capped = s_pair_surr > S_CAP
        T_hats = torch.empty((R_REPS, N_CAND), dtype=torch.float64)
        for r in range(R_REPS):
            Z = torch.randint(0, 2, (n, s_run), generator=torch.Generator().manual_seed(8000 + r),
                              dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
            SZ = (Z @ Z.T) / float(s_run)
            T_hats[r] = A_flat @ SZ.reshape(-1)
        D_hats = T_hats - T_hats[:, :1]
        max_diff_err = (D_hats[:, 1:] - D_exact[1:].unsqueeze(0)).abs().max(dim=1).values
        miss_diff = int((max_diff_err > eps / 2.0).sum())
        j_hat = D_hats.argmax(dim=1)
        regrets = T_max - T_exact[j_hat]
        miss_regret = int((regrets > eps).sum())
        sd_diff_med = float(D_hats[:, 1:].std(dim=0, unbiased=True).median())
        sd_abs_med = float(T_hats[:, 1:].std(dim=0, unbiased=True).median())
        ci_diff = cp_ci(miss_diff, R_REPS)
        ci_regret = cp_ci(miss_regret, R_REPS)
        by_eps[str(eps)] = {
            "eps": eps, "eta": eta,
            "s_union_cheb": s_union_cheb, "s_union_bern": s_union_bern,
            "s_pair_oracle": s_pair_oracle, "s_pair_surr": s_pair_surr,
            "rho": rho, "s_run": s_run, "capped": capped, "R": R_REPS,
            "miss_diff": miss_diff, "miss_diff_rate": miss_diff / R_REPS, "miss_diff_ci95": ci_diff,
            "miss_regret": miss_regret, "miss_regret_rate": miss_regret / R_REPS, "miss_regret_ci95": ci_regret,
            "o4_pass": (ci_diff[0] <= DELTA) if not capped else None,
            "o4_ci_lo_le_delta": ci_diff[0] <= DELTA,
            "sd_diff_median": sd_diff_med, "sd_abs_median": sd_abs_med,
            "sd_ratio_median": sd_diff_med / sd_abs_med,
        }

    return {
        "T_min": float(T_exact.min()), "T_max": T_max,
        "max_A_frob": math.sqrt(max_A_frob2), "max_A_off_frob": math.sqrt(float(A_off2.max())),
        "max_Delta_frob": math.sqrt(max_D_frob2), "max_Delta_off_frob": math.sqrt(float(Delta_off2.max())),
        "max_S_surr": math.sqrt(max_S2),
        "median_S_over_Delta": float((S_surr / Delta_frob2.sqrt()).median()),
        "o2": {"var_theory": var_theory, "var_emp": var_emp, "rel_err": o2_rel_err, "pass": o2_rel_err <= 0.03},
        "o3": {"max_Delta_minus_S": max_f2_viol, "pass": max_f2_viol <= 1e-10},
        "by_eps": by_eps,
    }


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    prev = json.loads(Path("reports/p8-l05-selection-coverage/results.json").read_text(encoding="utf-8"))
    families = {}
    for idx, name in enumerate(("B1", "B2", "B1s", "B2s")):
        families[name] = run_family(name, idx)

    o1 = {}
    for b in ("B1", "B2"):
        dmin = abs(families[b]["T_min"] - prev["cases"][b]["T_min"])
        dmax = abs(families[b]["T_max"] - prev["cases"][b]["T_max"])
        o1[b] = {"diff_T_min": dmin, "diff_T_max": dmax, "pass": max(dmin, dmax) <= 1e-9}

    go = all(families[f]["by_eps"][str(e)]["rho"] <= 0.5 for f in ("B1s", "B2s") for e in EPS_LIST)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
            "torch": torch.__version__, "scipy": scipy.__version__}
    out = {
        "git_sha": sha, "host": host,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "params": {"delta": DELTA, "eps_list": list(EPS_LIST), "N": N_CAND, "k": K_SEL, "R": R_REPS, "s_cap": S_CAP,
                   "seeds": {"B1": [5051, 5052], "B2": [5053, 5054], "B1s_swaps": "7001..7049",
                             "B2s_swaps": "7101..7149", "probes": "8000..9999", "o2": "9000..9003"}},
        "o1": o1, "decision": "GO" if go else "NO-GO", "families": families,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={out['decision']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
