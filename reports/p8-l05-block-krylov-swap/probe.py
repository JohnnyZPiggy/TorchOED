"""P8 / L05 probe: two-stage §358 block-Krylov swap brackets vs adaptive §337 Radau (#2628)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
def _load(name: str, rel: str):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

make_base = _load("lr2527", "reports/p8-l05-lowrank-differences/probe.py").make_base
radau_mod = _load("rad2527", "reports/p8-l05-radau-brackets/probe.py")
EPS_LIST, N_NEIGHBORS, N_PROBES, PROBE_SEED = (0.5, 0.1), 49, 16, 33700
CHECKPOINTS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)

def gl_nodes(n_nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    i = torch.arange(1, n_nodes, dtype=torch.float64)
    off = i / torch.sqrt(4.0 * i * i - 1.0)
    ev, V = torch.linalg.eigh(torch.diag(off, 1) + torch.diag(off, -1))
    x = 0.5 * (ev + 1.0); wx = V[0].square()
    return (1.0 - x) / x, wx / (x * x)

T64, W64 = gl_nodes(64)
T128, W128 = gl_nodes(128)

def _orthonorm_cols(X: torch.Tensor, V: torch.Tensor | None, ref_norms: torch.Tensor) -> torch.Tensor:
    cols = []
    for j in range(X.shape[1]):
        v = X[:, j].clone()
        if V is not None and V.shape[1] > 0:
            v = v - V @ (V.T @ v); v = v - V @ (V.T @ v)
        for _ in range(2):
            for c in cols: v = v - torch.dot(c, v) * c
        nrm = float(v.norm())
        if nrm > 1e-12 * float(ref_norms[j]) and nrm > 0.0: cols.append(v / nrm)
    return torch.stack(cols, dim=1) if cols else X.new_empty((X.shape[0], 0))

def eval_bracket(T: torch.Tensor, B_R: torch.Tensor, z_V: torch.Tensor, W_V: torch.Tensor,
                 m_last: int, K: int, sigma: int, l: float, u: float, M: float, b: float,
                 t_nodes: torch.Tensor, w_nodes: torch.Tensor) -> tuple[float, float, float, float]:
    s = W_V.shape[1]; T_sym = 0.5 * (T + T.T); ev, U_T = torch.linalg.eigh(T_sym)
    ev = ev.clamp_min(1e-15); Gz = U_T.T @ z_V; GW = U_T.T @ W_V
    evQ, UQ = torch.linalg.eigh(T_sym + sigma * (W_V @ W_V.T))
    I0 = sigma * float(((UQ.T @ z_V).square() * evQ.clamp_min(1e-15).log()).sum() - (Gz.square() * ev.log()).sum())
    inv_d = 1.0 / (ev.unsqueeze(0) + t_nodes.unsqueeze(1))
    y0 = torch.einsum("qd,d,ds->qs", inv_d, Gz, GW)
    B0 = torch.einsum("qd,di,dj->qij", inv_d, GW, GW)
    eye_s = torch.eye(s, dtype=torch.float64).unsqueeze(0)
    sol = torch.linalg.solve(eye_s + sigma * B0, y0.unsqueeze(-1)).squeeze(-1)
    f0 = (y0 * sol).sum(dim=1)
    if m_last > 0 and B_R.numel() > 0:
        Ul = U_T[-m_last:, :]
        cz = torch.einsum("md,qd,d->qm", Ul, inv_d, Gz)
        CW = torch.einsum("md,qd,ds->qms", Ul, inv_d, GW)
        rz_n = (cz @ B_R.T).norm(dim=1)
        rW_n = torch.linalg.svdvals(torch.einsum("rm,qms->qrs", B_R, CW))[:, 0]
    else:
        rz_n = torch.zeros_like(t_nodes); rW_n = torch.zeros_like(t_nodes)
    a_t = l + t_nodes; sq = math.sqrt(u / l); q = (sq - 1.0) / (sq + 1.0)
    q2K = 4.0 * (q ** (2 * K)); rtMb = math.sqrt(M * b)
    h_t = rtMb / a_t; g_t = torch.ones_like(a_t) if sigma == 1 else (1.0 + b / a_t)
    dy_ap, dy_res = (q2K * rtMb) / a_t, (rz_n * rW_n) / a_t
    dB_ap, dB_res = (q2K * b) / a_t, (rW_n * rW_n) / a_t
    dy, dB = torch.minimum(dy_ap, dy_res), torch.minimum(dB_ap, dB_res)
    ey, eB = 2.0 * g_t * h_t * dy, (g_t * g_t) * (h_t * h_t) * dB
    e_t = ey + eB
    e_ap = torch.where(dy_ap <= dy_res, ey, 0.0) + torch.where(dB_ap <= dB_res, eB, 0.0)
    int_lo = I0 - float((torch.minimum(f0, e_t) * w_nodes).sum())
    int_hi = I0 + float((e_t * w_nodes).sum())
    int_e, int_e_ap = float((e_t * w_nodes).sum()), float((e_ap * w_nodes).sum())
    sh_ap = (int_e_ap / int_e) if int_e > 0.0 else 0.0
    if sigma == 1: return int_lo, int_hi, sh_ap, 1.0 - sh_ap
    return -int_hi, -int_lo, sh_ap, 1.0 - sh_ap

def run_stage(matvec, z: torch.Tensor, W: torch.Tensor, sigma: int, l: float, u: float,
              etas: tuple[float, ...], check_t: tuple[float, ...] | None = None):
    X0 = torch.cat([z.unsqueeze(1), W], dim=1)
    M, b = float(z.square().sum()), float(torch.linalg.svdvals(W)[0].item() ** 2)
    Q = _orthonorm_cols(X0, None, X0.norm(dim=0))
    V = Q.clone(); T_cols: list[torch.Tensor] = []; out: dict[float, dict] = {}; o3_rec = None
    max_K = CHECKPOINTS[-1]; cset = set(CHECKPOINTS)
    for K in range(1, max_K + 1):
        m_last = Q.shape[1]
        if m_last > 0:
            Y = matvec(Q); h1 = V.T @ Y; R = Y - V @ h1; h2 = V.T @ R; R = R - V @ h2
            T_cols.append(h1 + h2); Q_next = _orthonorm_cols(R, V, Y.norm(dim=0))
        else:
            R = z.new_empty((z.shape[0], 0)); Q_next = z.new_empty((z.shape[0], 0))
        if K in cset or Q_next.shape[1] == 0:
            B_R = torch.linalg.qr(R, mode="reduced").R if (m_last > 0 and R.shape[1] > 0) else z.new_empty((0, 0))
            dim = V.shape[1]; T = z.new_zeros((dim, dim)); c0 = 0
            for tc in T_cols:
                r, w = tc.shape
                T[:c0, c0 : c0 + w] = tc[:c0, :]; T[c0 : c0 + w, :c0] = tc[:c0, :].T
                D = tc[c0 : c0 + w, :]; T[c0 : c0 + w, c0 : c0 + w] = 0.5 * (D + D.T); c0 += w
            z_V, W_V = V.T @ z, V.T @ W
            lo, hi, sh_ap, sh_res = eval_bracket(T, B_R, z_V, W_V, m_last, K, sigma, l, u, M, b, T64, W64)
            width = hi - lo; exact_done = (Q_next.shape[1] == 0)
            if check_t is not None and o3_rec is None and (K == 4 or exact_done):
                o3_rec = (T.clone(), B_R.clone(), z_V.clone(), W_V.clone(), m_last, K, M, b)
            for eta in etas:
                if eta not in out and (width <= eta or exact_done or K == max_K):
                    lo128, hi128, _, _ = eval_bracket(T, B_R, z_V, W_V, m_last, K, sigma, l, u, M, b, T128, W128)
                    qdisc = max(abs(lo - lo128), abs(hi - hi128))
                    out[eta] = {"K": K, "lo": lo, "hi": hi, "width": width, "stopped": bool(width <= eta or exact_done),
                                "qdisc": qdisc, "sh_ap": sh_ap, "sh_res": sh_res, "b": b}
            if len(out) == len(etas) or exact_done:
                for eta in etas: out.setdefault(eta, out[next(iter(out))])
                return out, o3_rec
        if Q_next.shape[1] > 0: V = torch.cat([V, Q_next], dim=1)
        Q = Q_next
    return out, o3_rec

def oracle_o2() -> dict:
    ref = math.log(5.0 / 4.0); errs = []
    for diag_v in ([1.0, 4.0], [1.0, 4.0, 2.0]):
        A = torch.diag(torch.tensor(diag_v, dtype=torch.float64))
        W = torch.zeros((len(diag_v), 1), dtype=torch.float64); W[1, 0] = 1.0
        z = torch.ones(len(diag_v), dtype=torch.float64)
        res, _ = run_stage(lambda Q, A=A: A @ Q, z, W, +1, 1.0, 4.0, (1e-12,))
        r = res[1e-12]; errs.append(max(abs(r["lo"] - ref), abs(r["hi"] - ref)))
    return {"pass": max(errs) <= 1e-12, "max_err": max(errs), "errs": errs}

def check_o3_pointwise(X: torch.Tensor, W: torch.Tensor, z: torch.Tensor, sigma: int, l: float, u: float, rec) -> float:
    T, B_R, z_V, W_V, m_last, K, M, b = rec; ev, U_T = torch.linalg.eigh(0.5 * (T + T.T))
    ev = ev.clamp_min(1e-15); Gz, GW = U_T.T @ z_V, U_T.T @ W_V; s = W.shape[1]
    eye_n, eye_s = torch.eye(X.shape[0], dtype=torch.float64), torch.eye(s, dtype=torch.float64)
    sq = math.sqrt(u / l); q = (sq - 1.0) / (sq + 1.0); q2K = 4.0 * (q ** (2 * K)); rtMb = math.sqrt(M * b)
    max_excess = 0.0
    for t in (0.0, 1.0, u):
        Ht_z = torch.linalg.solve(X + t * eye_n, z); Ht_W = torch.linalg.solve(X + t * eye_n, W)
        yt, Bt = W.T @ Ht_z, W.T @ Ht_W
        ft = float(yt @ torch.linalg.solve(eye_s + sigma * Bt, yt))
        inv_d = 1.0 / (ev + t); y0 = GW.T @ (inv_d * Gz); B0 = (GW.T * inv_d) @ GW
        f0 = float(y0 @ torch.linalg.solve(eye_s + sigma * B0, y0))
        if m_last > 0 and B_R.numel() > 0:
            Ul = U_T[-m_last:, :]; rzn = float((B_R @ (Ul @ (inv_d * Gz))).norm())
            rWn = float(torch.linalg.svdvals(B_R @ (Ul @ (inv_d.unsqueeze(1) * GW)))[0])
        else:
            rzn = rWn = 0.0
        at = l + t; ht = rtMb / at; gt = 1.0 if sigma == 1 else (1.0 + b / at)
        dy = min(q2K * rtMb, rzn * rWn) / at; dB = min(q2K * b, rWn * rWn) / at
        et = 2.0 * gt * ht * dy + (gt * gt) * (ht * ht) * dB
        max_excess = max(max_excess, (abs(ft - f0) - et) / max(1.0, abs(ft)))
    return max_excess

def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o2 = oracle_o2(); assert o2["pass"], f"O2 FAIL: {o2}"
    ref2527 = {(r["base"], r["eps"]): r["matvecs_adaptive"]
               for r in json.loads((ROOT / "reports/p8-l05-radau-brackets/results.json").read_text())["rows"]}
    etas = tuple(e / 16.0 for e in EPS_LIST)
    o1_viols = 0; o1_max_err = o3_max_excess = max_qdisc = 0.0; o3_checked = 0; rows = []
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname); n, m, inv_s2 = U.shape[0], U.shape[1], 1.0 / s2
        k_sel, q_idx = int(w0.sum()), r_list.index(4)
        sel, unsel, col_n2 = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten(), U.square().sum(dim=0)
        U_A = U[:, sel]; u_A = 1.0 + inv_s2 * float((w0 * col_n2).sum()); s_inv = math.sqrt(inv_s2)
        ev_A, V_A = torch.linalg.eigh(inv_s2 * (U_A @ U_A.T))
        Z = torch.randint(0, 2, (n, N_PROBES), generator=torch.Generator().manual_seed(PROBE_SEED), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        tr_A = ((V_A.T @ Z).square() * torch.log1p(ev_A.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
        A_lan = [radau_mod.run_lanczos(lambda v, Ua=U_A: v + inv_s2 * (Ua @ (Ua.T @ v)), Z[:, p], n) for p in range(N_PROBES)]
        base_kA_once = {e: sum(radau_mod.eval_from_tridiag(A_lan[p][0], A_lan[p][1], 1.0, u_A, float(n), etas)[e / 16.0]["K"] for p in range(N_PROBES)) for e in EPS_LIST}
        acc = {e: {"mv": [], "stopped": 0, "sh_ap": [], "sh_res": [], "b_del": [], "b_add": [], "kQ_sum": 0, "kA_sum": 0} for e in EPS_LIST}
        mv_A = lambda Q, Ua=U_A: Q + inv_s2 * (Ua @ (Ua.T @ Q))
        n_swaps = N_NEIGHBORS; l2_t0 = time.perf_counter()
        for j in range(1, n_swaps + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            out_i, in_i = sel[torch.randperm(k_sel, generator=g)[:4]], unsel[torch.randperm(m - k_sel, generator=g)[:4]]
            w_C = w0.clone(); w_C[out_i] = 0.0; w_Q = w_C.clone(); w_Q[in_i] = 1.0
            U_C, U_Q = U[:, torch.nonzero(w_C).flatten()], U[:, torch.nonzero(w_Q).flatten()]
            u_C = 1.0 + inv_s2 * float((w_C * col_n2).sum()); u_pair = max(u_A, 1.0 + inv_s2 * float((w_Q * col_n2).sum()))
            W_D, W_R = s_inv * U[:, out_i], s_inv * U[:, in_i]
            ev_Q, V_Q = torch.linalg.eigh(inv_s2 * (U_Q @ U_Q.T))
            tr_Q = ((V_Q.T @ Z).square() * torch.log1p(ev_Q.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
            mv_C = lambda Q, Uc=U_C: Q + inv_s2 * (Uc @ (Uc.T @ Q))
            mv_Q1 = lambda v, Uq=U_Q: v + inv_s2 * (Uq @ (Uq.T @ v))
            k_ap_max = max(radau_mod.k_apriori(1.0, u_pair, float(n), e / 16.0, n) for e in EPS_LIST)
            for p in range(N_PROBES):
                do_o3 = (bname == "B1" and o3_checked < 20)
                r_del, o3_d = run_stage(mv_A, Z[:, p], W_D, -1, 1.0, u_A, etas, (0.0, 1.0, u_A) if do_o3 else None)
                r_add, o3_a = run_stage(mv_C, Z[:, p], W_R, +1, 1.0, u_C, etas, (0.0, 1.0, u_C) if do_o3 else None)
                if do_o3:
                    X_A = torch.eye(n, dtype=torch.float64) + inv_s2 * (U_A @ U_A.T)
                    X_C = torch.eye(n, dtype=torch.float64) + inv_s2 * (U_C @ U_C.T)
                    o3_max_excess = max(o3_max_excess, check_o3_pointwise(X_A, W_D, Z[:, p], -1, 1.0, u_A, o3_d),
                                        check_o3_pointwise(X_C, W_R, Z[:, p], +1, 1.0, u_C, o3_a))
                    o3_checked += 1
                res_A = radau_mod.eval_from_tridiag(A_lan[p][0], A_lan[p][1], 1.0, u_pair, float(n), etas)
                res_Q = radau_mod.run_lanczos(mv_Q1, Z[:, p], k_ap_max, 1.0, u_pair, etas)
                truth = float(tr_Q[p] - tr_A[p])
                for e in EPS_LIST:
                    rd, ra, st = r_del[e / 16.0], r_add[e / 16.0], acc[e]
                    lo, hi, qd = rd["lo"] + ra["lo"], rd["hi"] + ra["hi"], rd["qdisc"] + ra["qdisc"]
                    max_qdisc = max(max_qdisc, qd)
                    tol = 1e-9 * max(1.0, abs(truth)) + qd
                    if truth < lo - tol or truth > hi + tol:
                        o1_viols += 1; o1_max_err = max(o1_max_err, max(lo - truth, truth - hi))
                    st["mv"].append(5 * (rd["K"] + ra["K"]))
                    st["stopped"] += int(rd["stopped"] and ra["stopped"])
                    st["sh_ap"].append(0.5 * (rd["sh_ap"] + ra["sh_ap"])); st["sh_res"].append(0.5 * (rd["sh_res"] + ra["sh_res"]))
                    st["b_del"].append(rd["b"]); st["b_add"].append(ra["b"])
                    st["kA_sum"] += res_A[e / 16.0]["K"]; st["kQ_sum"] += res_Q[e / 16.0]["K"]
        for e in EPS_LIST:
            st = acc[e]; tot_bk = sum(st["mv"]); b_i = ref2527[(bname, e)]; b_ii = st["kQ_sum"] + base_kA_once[e]
            rows.append({"base": bname, "eps": e, "n_pairs": len(st["mv"]), "stopped": st["stopped"],
                         "mv_bk_median": statistics.median(st["mv"]), "mv_bk_max": max(st["mv"]), "mv_bk_total": tot_bk,
                         "baseline_i_reported": b_i, "baseline_i_recomp": st["kA_sum"] + st["kQ_sum"], "baseline_ii_amortised": b_ii,
                         "ratio_to_i": tot_bk / b_i, "ratio_to_ii": tot_bk / b_ii,
                         "share_apriori_median": statistics.median(st["sh_ap"]), "share_residual_median": statistics.median(st["sh_res"]),
                         "b_del_median": statistics.median(st["b_del"]), "b_add_median": statistics.median(st["b_add"])})
    l2_rows = [r for r in rows if r["base"] == "L2"]
    oracles_ok = (o1_viols == 0 and o2["pass"] and o3_max_excess <= 1e-9)
    if oracles_ok and all(r["stopped"] == r["n_pairs"] and r["ratio_to_ii"] <= 0.5 for r in l2_rows): decision = "BK-GO"
    elif oracles_ok and all(r["stopped"] == r["n_pairs"] and r["ratio_to_ii"] <= 1.0 for r in l2_rows): decision = "BK-COMPETITIVE"
    else: decision = "BK-NO-GO"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {"git_sha": sha, "host": {"os": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(), "torch": torch.__version__},
           "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "seeds": {"probes": PROBE_SEED, "swaps": "100000 + 10000*f + 1000*q + j (r=4, j=1..49)"},
           "oracles": {"O1_violations": o1_viols, "O1_max_err": o1_max_err, "O2": o2,
                       "O3_checked_pairs": o3_checked, "O3_max_rel_excess": o3_max_excess, "O3_pass": bool(o3_max_excess <= 1e-9),
                       "max_quad_disc_64_vs_128": max_qdisc},
           "decision": decision, "rows": rows}
    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Decision: {decision} | O1={o1_viols} O2={o2['pass']} O3={o3_max_excess:.2e} qdisc={max_qdisc:.2e} | wall={out['wall_sec']}s cpu={out['cpu_sec']}s")

if __name__ == "__main__":
    main()
