"""P8 / L05 research probe: coverage of reused-probe stochastic log-det brackets under design selection (§198(c))."""
from __future__ import annotations
import json, math, platform, subprocess, sys, time
from pathlib import Path
import scipy, scipy.stats, torch
from torchoed.solvers.sensor import sensor_logdet_bounds

S_LIST, ETA, L_STEPS, R_REPS, N_CAND, K_SEL = (20, 50, 200), 0.1, 10, 2000, 50, 8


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


def run_case(name: str):
    U, ws, sigma = make_case(name)
    n, inv_s2 = U.shape[0], 1.0 / (sigma * sigma)
    eye_n = torch.eye(n, dtype=torch.float64)
    # Exact T(w_j) by dense slogdet, and eigendecomposition of log(I + H_j) (rank <= k = 8 < lanczos_steps = 10)
    T_exact = torch.empty(N_CAND, dtype=torch.float64)
    Q_list, ev_list = [], []
    for j, w in enumerate(ws):
        H = inv_s2 * (U @ (w.unsqueeze(1) * U.T))
        T_exact[j] = float(torch.linalg.slogdet(eye_n + H).logabsdet)
        ev, V = torch.linalg.eigh(H)
        mask = ev > 1e-14
        Q_list.append(V[:, mask])
        ev_list.append(torch.log1p(ev[mask]))

    # Oracle check: verify fast exact-rank-k evaluation matches sensor_logdet_bounds on w_0 for r=0..4, s=20
    oracle_max_err = 0.0
    for r in range(5):
        g_lib = torch.Generator().manual_seed(6000 + r)
        lib = sensor_logdet_bounds(U, ws[0], sigma=sigma, probes=20, lanczos_steps=L_STEPS, eta=ETA, generator=g_lib)
        g_ref = torch.Generator().manual_seed(6000 + r)
        Z = torch.randint(0, 2, (n, 20), generator=g_ref, dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        q_mean = float(((Q_list[0].T @ Z).square() * ev_list[0][:, None]).sum(0).mean())
        oracle_max_err = max(oracle_max_err, abs(q_mean / (1.0 + ETA) - lib["lower"]), abs(q_mean / (1.0 - ETA) - lib["upper"]))

    # Stack (N, k_max, n) for vectorized evaluation across all N=50 designs
    k_max = max(q.shape[1] for q in Q_list)
    Qt = torch.zeros((N_CAND, k_max, n), dtype=torch.float64)
    Lv = torch.zeros((N_CAND, k_max), dtype=torch.float64)
    for j, (Q, ev) in enumerate(zip(Q_list, ev_list)):
        Qt[j, :Q.shape[1]] = Q.T
        Lv[j, :ev.shape[0]] = ev

    results = {}
    for s in S_LIST:
        m_fix = m_sel = m_fresh = m_union = 0
        for r in range(R_REPS):
            Z = torch.randint(0, 2, (n, s), generator=torch.Generator().manual_seed(6000 + r),
                              dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
            # (N, k_max, s) -> mean over s probes: (N,)
            means = (torch.einsum("nkm,ms->nks", Qt, Z).square() * Lv[:, :, None]).sum(1).mean(1)
            lo, hi = means / (1.0 + ETA), means / (1.0 - ETA)
            cov = (lo <= T_exact) & (T_exact <= hi)
            m_fix += int(not bool(cov[0]))
            m_union += int(not bool(cov.all()))
            w_hat = int(means.argmax())
            m_sel += int(not bool(cov[w_hat]))
            Zf = torch.randint(0, 2, (n, s), generator=torch.Generator().manual_seed(16000 + r),
                               dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
            mf = float(((Q_list[w_hat].T @ Zf).square() * ev_list[w_hat][:, None]).sum(0).mean())
            m_fresh += int(not (mf / (1.0 + ETA) <= float(T_exact[w_hat]) <= mf / (1.0 - ETA)))
        results[str(s)] = {
            "s": s, "R": R_REPS,
            "fixed_miss": m_fix, "fixed_rate": m_fix / R_REPS, "fixed_ci95": cp_ci(m_fix, R_REPS),
            "reuse_miss": m_sel, "reuse_rate": m_sel / R_REPS, "reuse_ci95": cp_ci(m_sel, R_REPS),
            "fresh_miss": m_fresh, "fresh_rate": m_fresh / R_REPS, "fresh_ci95": cp_ci(m_fresh, R_REPS),
            "union_any_miss": m_union, "union_any_rate": m_union / R_REPS, "union_any_ci95": cp_ci(m_union, R_REPS),
        }
    return {"T_min": float(T_exact.min()), "T_max": float(T_exact.max()), "oracle_max_err": oracle_max_err, "by_s": results}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    cases = {"B1": run_case("B1"), "B2": run_case("B2")}
    delta = 0.05
    s_cheb_single = math.ceil(2.0 / (delta * ETA * ETA))
    s_cheb_union = math.ceil(2.0 * N_CAND / (delta * ETA * ETA))
    s_bern_union = math.ceil((16.0 + 4.0 * ETA) * math.log(2.0 * N_CAND / delta) / (ETA * ETA))
    costs = {"delta": delta, "eta": ETA, "N": N_CAND, "s_cheb_single": s_cheb_single,
             "s_cheb_union": s_cheb_union, "s_bern_union": s_bern_union,
             "fresh_vs_union_cheb_probe_ratio": s_cheb_single / s_cheb_union,
             "fresh_vs_union_bern_probe_ratio": s_cheb_single / s_bern_union}
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
            "torch": torch.__version__, "scipy": scipy.__version__}
    out = {"git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
           "cpu_sec": round(time.process_time() - c0, 4), "costs": costs, "cases": cases}
    lines = ["{", f'  "git_sha": {json.dumps(sha)},', f'  "host": {json.dumps(host)},',
             f'  "wall_sec": {out["wall_sec"]},', f'  "cpu_sec": {out["cpu_sec"]},',
             f'  "costs": {json.dumps(costs)},', '  "cases": {',
             f'    "B1": {json.dumps(cases["B1"])},', f'    "B2": {json.dumps(cases["B2"])}', "  }", "}"]
    Path(__file__).with_name("results.json").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
