"""P8 / L05 probe: deterministic capacitance brackets of low-rank log-det differences vs probe counts."""
from __future__ import annotations
import json, math, platform, subprocess, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports/p8-l05-paired-differences"))
from probe import make_case

DELTA, EPS_LIST, N_CAND = 0.05, (0.5, 0.1), 50
TAUS = tuple(10.0 ** (-p) for p in range(2, 13))


def make_base(name: str):
    if name in ("B1", "B2"):
        U, ws, sigma = make_case(name)
        return U, ws[0], sigma * sigma, (1, 2, 4, 8)
    if name == "L1":
        U = torch.randn(2000, 1000, generator=torch.Generator().manual_seed(5061), dtype=torch.float64).T / (1000 ** 0.5)
        s2, s0 = 0.1, 5062
    else:
        G = torch.randn(2000, 1000, generator=torch.Generator().manual_seed(5063), dtype=torch.float64)
        U = torch.logspace(0, -4, 1000, dtype=torch.float64).sqrt().unsqueeze(1) * G.T
        s2, s0 = 1e-3, 5064
    w0 = torch.zeros(2000, dtype=torch.float64)
    w0[torch.rand(2000, generator=torch.Generator().manual_seed(s0)).topk(200).indices] = 1.0
    return U, w0, s2, (1, 4, 16, 64)


def apply_a(U_S: torch.Tensor, inv_s2: float, V: torch.Tensor) -> torch.Tensor:
    return V + inv_s2 * (U_S @ (U_S.T @ V))


def cg_solve_batch(U_S: torch.Tensor, inv_s2: float, B_rhs: torch.Tensor, tau: float, max_iter: int = 2000):
    n, nc = B_rhs.shape
    X = torch.zeros_like(B_rhs)
    R = B_rhs.clone()
    P = R.clone()
    rr = R.square().sum(dim=0)
    active = rr.sqrt() > tau
    matvecs = 0
    for _ in range(max_iter):
        if not bool(active.any()):
            break
        idx = torch.nonzero(active).flatten()
        matvecs += int(idx.numel())
        Pa = P[:, idx]
        AP = apply_a(U_S, inv_s2, Pa)
        pAp = (Pa * AP).sum(dim=0)
        rr_a = rr[idx]
        alpha = torch.where(pAp > 0.0, rr_a / pAp.clamp_min(1e-300), 0.0)
        X[:, idx] = X[:, idx] + Pa * alpha.unsqueeze(0)
        R[:, idx] = R[:, idx] - AP * alpha.unsqueeze(0)
        rr_new = R[:, idx].square().sum(dim=0)
        beta = torch.where(rr_a > 0.0, rr_new / rr_a.clamp_min(1e-300), 0.0)
        rr[idx] = rr_new
        still = rr_new.sqrt() > tau
        P[:, idx] = torch.where(still.unsqueeze(0), R[:, idx] + Pa * beta.unsqueeze(0), 0.0)
        if not bool(still.all()):
            done = idx[~still]
            matvecs += int(done.numel())
            r_true = B_rhs[:, done] - apply_a(U_S, inv_s2, X[:, done])
            rt2 = r_true.square().sum(dim=0)
            reopen = rt2.sqrt() > tau
            if bool(reopen.any()):
                ro = done[reopen]
                R[:, ro] = r_true[:, reopen]
                P[:, ro] = r_true[:, reopen]
                rr[ro] = rt2[reopen]
            active[done] = reopen
    # Explicit true residual recomputation for all columns entering eta (F3 / O3)
    matvecs += nc
    rho = (B_rhs - apply_a(U_S, inv_s2, X)).norm(dim=0)
    return X, rho, matvecs


def cap_bracket(U_C: torch.Tensor, X_C: torch.Tensor, u_norm_C: torch.Tensor, rho_C: torch.Tensor,
                loc_in: torch.Tensor, loc_out: torch.Tensor, inv_s2: float, s2: float):
    loc = torch.cat([loc_in, loc_out])
    r = int(loc_in.numel())
    V = U_C[:, loc]
    X = X_C[:, loc]
    G_raw = V.T @ X
    G_hat = 0.5 * (G_raw + G_raw.T)
    c_inv = torch.cat([torch.full((r,), s2, dtype=torch.float64), torch.full((r,), -s2, dtype=torch.float64)])
    E_hat = G_hat + torch.diag(c_inv)
    un = u_norm_C[loc]
    rh = rho_C[loc]
    R_mat = torch.maximum(un.unsqueeze(1) * rh.unsqueeze(0), un.unsqueeze(0) * rh.unsqueeze(1))
    eta = float(R_mat.norm())
    lam = torch.linalg.eigvalsh(E_hat).abs()
    if float(lam.min()) <= eta:
        return None
    const_c = 2.0 * r * math.log(inv_s2)
    L = const_c + float(torch.log(lam - eta).sum())
    U = const_c + float(torch.log(lam + eta).sum())
    return L, U


def probe_counts(max_A_frob2: float, max_D_frob2: float, T_max: float, lam_list: list[float], eps: float):
    s_cheb = math.ceil(8.0 * N_CAND * max_A_frob2 / (DELTA * eps * eps))
    eta = eps / (2.0 * T_max)
    s_bern = max(
        max(1, math.ceil((16.0 + 4.0 * eta) * min(1.0, math.log1p(L) / (L * (math.log1p(L) / L)))
                         * math.log(2.0 * N_CAND / DELTA) / (eta * eta)))
        for L in lam_list
    )
    s_pair_oracle = math.ceil(8.0 * (N_CAND - 1) * max_D_frob2 / (DELTA * eps * eps))
    return {"s_union_cheb": s_cheb, "s_union_bern": s_bern, "s_pair_oracle": s_pair_oracle,
            "P_lb": min(s_cheb, s_bern, s_pair_oracle)}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    rows, o1_max_rel, o2_viols, o3_min_eig, o4_diffs = [], 0.0, 0, {}, {}
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2 = U.shape[0], U.shape[1], 1.0 / s2
        k = int(w0.sum())
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        U_S, col_n2 = U[:, sel], U.square().sum(dim=0)
        H0 = inv_s2 * (U_S @ U_S.T)
        ev0, V0 = torch.linalg.eigh(H0)
        small_min = float(torch.linalg.eigvalsh(U_S.T @ U_S).min())
        o3_min_eig[bname] = {"small_side": min(1.0, 1.0 + inv_s2 * small_min), "dense_eigh": float(1.0 + ev0.min())}
        assert o3_min_eig[bname]["small_side"] >= 1.0 - 1e-10, f"O3 fail on {bname}: {o3_min_eig[bname]}"
        lv0 = torch.log1p(ev0.clamp_min(0.0))
        T0 = float(lv0.sum())
        A0 = (V0 * lv0.unsqueeze(0)) @ V0.T
        A0_frob2 = float(lv0.square().sum())
        lam0 = float(inv_s2 * (w0 * col_n2).sum())
        if bname in ("B1", "B2"):
            U_ref, ws_ref, sig_ref = make_case(bname)
            H_ref = (1.0 / (sig_ref * sig_ref)) * (U_ref @ (ws_ref[0].unsqueeze(1) * U_ref.T))
            T0_ref = float(torch.log1p(torch.linalg.eigvalsh(H_ref).clamp_min(0.0)).sum())
            o4_diffs[bname] = abs(T0 - T0_ref)
            assert o4_diffs[bname] <= 1e-12, f"O4 fail on {bname}: {o4_diffs[bname]}"
        A_dense = torch.eye(n, dtype=torch.float64) + H0

        for q_idx, r in enumerate(r_list):
            swaps, union_set = [], set()
            for j in range(1, N_CAND):
                g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
                out = sel[torch.randperm(k, generator=g)[:r]]
                inn = unsel[torch.randperm(m - k, generator=g)[:r]]
                swaps.append((inn, out))
                union_set.update(inn.tolist())
                union_set.update(out.tolist())
            C_list = sorted(union_set)
            C_idx = torch.tensor(C_list, dtype=torch.int64)
            pos = {c: i for i, c in enumerate(C_list)}
            loc_swaps = [(torch.tensor([pos[int(c)] for c in inn], dtype=torch.int64),
                          torch.tensor([pos[int(c)] for c in out], dtype=torch.int64)) for inn, out in swaps]
            U_C = U[:, C_idx]
            u_norm_C = U_C.norm(dim=0)

            # Exact eigh differences and probe bounds
            D_exact = [0.0]
            max_A_frob2, max_D_frob2, T_max, lam_list = A0_frob2, 0.0, T0, [lam0]
            for inn, out in swaps:
                wj = w0.clone()
                wj[out], wj[inn] = 0.0, 1.0
                Us_j = U[:, torch.nonzero(wj).flatten()]
                Hj = inv_s2 * (Us_j @ Us_j.T)
                ev, V = torch.linalg.eigh(Hj)
                lv = torch.log1p(ev.clamp_min(0.0))
                Tj = float(lv.sum())
                D_exact.append(Tj - T0)
                T_max = max(T_max, Tj)
                max_A_frob2 = max(max_A_frob2, float(lv.square().sum()))
                Aj = (V * lv.unsqueeze(0)) @ V.T
                max_D_frob2 = max(max_D_frob2, float((Aj - A0).square().sum()))
                lam_list.append(float(inv_s2 * (wj * col_n2).sum()))

            # O1: exact dense solve F1 identity check
            X_ex = torch.linalg.solve(A_dense, U_C)
            c_inv = torch.cat([torch.full((r,), s2, dtype=torch.float64), torch.full((r,), -s2, dtype=torch.float64)])
            const_c = 2.0 * r * math.log(inv_s2)
            for j, (li, lo) in enumerate(loc_swaps, start=1):
                loc = torch.cat([li, lo])
                G = U_C[:, loc].T @ X_ex[:, loc]
                E = 0.5 * (G + G.T) + torch.diag(c_inv)
                D_cap = const_c + float(torch.linalg.slogdet(E).logabsdet)
                rel = abs(D_cap - D_exact[j]) / max(1.0, abs(D_exact[j]))
                o1_max_rel = max(o1_max_rel, rel)
                assert rel <= 1e-8, f"O1 fail {bname} r={r} j={j}: rel={rel}"

            # Matrix-free CG over tau schedule
            acc = {e: None for e in EPS_LIST}
            cum_mv = 0
            for tau in TAUS:
                X_C, rho_C, mv = cg_solve_batch(U_S, inv_s2, U_C, tau)
                cum_mv += mv
                Ls, Us, ok_margin = [0.0], [0.0], True
                for j, (li, lo) in enumerate(loc_swaps, start=1):
                    br = cap_bracket(U_C, X_C, u_norm_C, rho_C, li, lo, inv_s2, s2)
                    if br is None:
                        ok_margin = False
                    else:
                        Lj, Uj = br
                        if D_exact[j] < Lj - 1e-9 or D_exact[j] > Uj + 1e-9:
                            o2_viols += 1
                            raise AssertionError(f"O2 FAIL {bname} r={r} tau={tau} j={j}: D={D_exact[j]} not in [{Lj}, {Uj}]")
                        Ls.append(Lj)
                        Us.append(Uj)
                if ok_margin:
                    max_hw = max(0.5 * (Us[j] - Ls[j]) for j in range(1, N_CAND))
                    mids = [0.5 * (Ls[j] + Us[j]) for j in range(N_CAND)]
                    j_hat = max(range(N_CAND), key=lambda j: mids[j])
                    cert_reg = max(Us) - Ls[j_hat]
                    true_reg = max(D_exact) - D_exact[j_hat]
                    for e in EPS_LIST:
                        if acc[e] is None and max_hw <= e / 2.0:
                            acc[e] = {"tau_star": tau, "M_det": mv, "cum_matvecs": cum_mv, "max_hw": max_hw,
                                      "cert_regret": cert_reg, "true_regret": true_reg}
                if all(acc[e] is not None for e in EPS_LIST):
                    break

            for e in EPS_LIST:
                pc = probe_counts(max_A_frob2, max_D_frob2, T_max, lam_list, e)
                a = acc[e]
                rho_det = None if a is None else a["M_det"] / pc["P_lb"]
                m_star = None if a is None else pc["P_lb"] / (a["M_det"] / len(C_list))
                rows.append({"base": bname, "r": r, "eps": e, "C_size": len(C_list),
                             "P_lb": pc["P_lb"], "probe_counts": pc, "det": a,
                             "rho_det": rho_det, "m_star": m_star})
            print(f"{bname} r={r:2d} |C|={len(C_list):4d} eps=0.5: tau={acc[0.5]['tau_star'] if acc[0.5] else None} "
                  f"eps=0.1: tau={acc[0.1]['tau_star'] if acc[0.1] else None}", flush=True)

    dom = all(row["rho_det"] is not None and row["rho_det"] <= 0.01 for row in rows)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "params": {"delta": DELTA, "eps_list": list(EPS_LIST), "N": N_CAND,
                   "seeds": {"B1": [5051, 5052], "B2": [5053, 5054], "L1": [5061, 5062], "L2": [5063, 5064],
                             "swaps": "100000 + 10000*f + 1000*q + j"}},
        "oracles": {"o1_max_rel_err": o1_max_rel, "o2_violations": o2_viols,
                    "o3_min_eig": o3_min_eig, "o4_diffs": o4_diffs},
        "decision": "DET-DOMINATES" if dom else "MIXED",
        "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={out['decision']} o1={o1_max_rel:.3e} o2={o2_viols} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
