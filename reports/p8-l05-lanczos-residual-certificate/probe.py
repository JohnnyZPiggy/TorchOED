"""P8 / L05 probe: §356(b) Lanczos residual certificate on B2 and reorthogonalised intersection fix (#2612)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from pathlib import Path
import mpmath as mp
import torch
from torchoed.solvers.sensor import _build_jacobi, _radau_step_bounds

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("r2579", ROOT / "reports/p8-l05-library-ordering/probe.py")
r2579 = importlib.util.module_from_spec(_s); _s.loader.exec_module(r2579)
make_base, EPS_LIST, N_NEIGHBORS, N_PROBES, PROBE_SEED, tally = r2579.make_base, r2579.EPS_LIST, r2579.N_NEIGHBORS, r2579.N_PROBES, r2579.PROBE_SEED, r2579.tally

def sec356_from_mats(V: torch.Tensor, XV: torch.Tensor, T_H: torch.Tensor, v_unnorm: torch.Tensor, beta: float, M: float) -> dict:
    n, k = V.shape; T = T_H + torch.eye(k, dtype=torch.float64)
    S = V.T @ V; S = 0.5 * (S + S.T); evS, QS = torch.linalg.eigh(S)
    omega = float((evS - 1.0).abs().max().item())
    omega_inf = omega + math.ldexp(k * n, -53)
    F = XV - V @ T; F[:, -1] = F[:, -1] - v_unnorm
    phi = float(torch.linalg.svdvals(F)[0].item())
    vhat = v_unnorm / beta if beta > 0.0 else torch.zeros_like(v_unnorm)
    vhat_n, Vtv = float(vhat.norm().item()), V.T @ vhat
    evT, QT = torch.linalg.eigh(T); a, normT = float(evT[0].item()), float(evT.abs().max().item())
    out = {"omega": omega, "omega_inf": omega_inf, "phi": phi, "beta": beta, "vhat_norm": vhat_n, "Vtv_norm": float(Vtv.norm().item()),
           "a": a, "normT": normT, "applicable": False, "applicable_inf": False}
    if omega < 1.0 and a > 0.0:
        normlogT = float(evT.log().abs().max().item())
        G = float(M * (QT[0].square() * evT.log()).sum().item())
        Utv_n = float(((QS.T @ Vtv).square() / evS.clamp_min(1e-300)).sum().sqrt().item())
        out.update({"applicable": True, "normlogT": normlogT, "G": G, "Utv_norm": Utv_n})
        for suf, om_u, ph_u in (("", omega, phi), ("_inf", omega_inf, phi + 1e-14 * normT)):
            if om_u >= 1.0: continue
            if suf == "_inf": out["applicable_inf"] = True
            rt = math.sqrt(1.0 - om_u); d, c = om_u / (1.0 + rt), 1.0 / rt
            r0 = c * (abs(beta) * vhat_n + ph_u); tl = 0.5 * M * r0 * r0
            Lp = M * ((2.0 * c * d * normT + r0) / min(1.0, a) + 2.0 * d * normlogT)
            Lo = M * ((2.0 * c * d * normT + c * (abs(beta) * Utv_n + ph_u)) / min(1.0, a) + 2.0 * d * normlogT)
            out.update({f"lo_plain{suf}": G - Lp - tl, f"hi_plain{suf}": G + Lp, f"w_plain{suf}": 2.0 * Lp + tl,
                        f"lo_ov{suf}": G - Lo - tl, f"hi_ov{suf}": G + Lo, f"w_ov{suf}": 2.0 * Lo + tl})
    return out

def run_lanczos(U: torch.Tensor, inv_s2: float, Z: torch.Tensor, Lam: float, quad_tol: float, mode: str, *, diag: bool = True, capture_b2: dict | None = None, inflate_phi: bool = False):
    n, B = Z.shape; j = n; znorm2 = Z.square().sum(dim=0); znorm = znorm2.sqrt()
    q = torch.where(znorm.unsqueeze(0) > 0.0, Z / znorm.clamp_min(1e-300).unsqueeze(0), 0.0)
    q_prev = torch.zeros_like(q)
    V_hist = Z.new_zeros((j, n, B)) if (mode == "R1" or diag) else None
    XV_hist = Z.new_zeros((j, n, B)) if mode == "R1" else None
    alpha, beta = Z.new_zeros((j, B)), Z.new_zeros((j, B))
    term_tol, done, mv, diag_mv, stalled, radau_excl = 1e-14 * Lam, (znorm == 0.0), 0, 0, 0, 0
    lower, upper, stop_k, stop_v, recs = Z.new_zeros((B,)), Z.new_zeros((B,)), [0] * B, [None] * B, [None] * B
    for t in range(j):
        act = (~done).nonzero(as_tuple=False).flatten()
        if act.numel() == 0: break
        mv += int(act.numel()); q_act = q[:, act]
        if V_hist is not None: V_hist[t, :, act] = q_act
        v_raw = inv_s2 * (U @ (U.T @ q_act))
        if XV_hist is not None: XV_hist[t, :, act] = q_act + v_raw
        if mode == "R1":
            alpha[t, act] = (q_act * v_raw).sum(dim=0); Vk = V_hist[: t + 1, :, act]
            v = v_raw - torch.einsum("knb,kb->nb", Vk, torch.einsum("knb,nb->kb", Vk, v_raw))
            v = v - torch.einsum("knb,kb->nb", Vk, torch.einsum("knb,nb->kb", Vk, v))
        else:
            v = v_raw - (beta[t - 1, act].unsqueeze(0) * q_prev[:, act] if t > 0 else 0.0)
            a_t = (q_act * v).sum(dim=0); alpha[t, act] = a_t; v = v - a_t.unsqueeze(0) * q_act
        b_t = v.norm(dim=0); beta[t, act] = b_t; k = t + 1
        if mode == "P":
            tm = b_t <= term_tol
            if bool(tm.any()):
                tc = act[tm]; ev, V = torch.linalg.eigh(_build_jacobi(alpha, beta, k, tc))
                lower[tc] = upper[tc] = znorm2[tc] * (V[:, 0, :].square() * torch.log1p(ev.clamp_min(0.0))).sum(dim=1); done[tc] = True
                tidx = tm.nonzero(as_tuple=False).flatten()
                for il, p_i in enumerate(tc.tolist()): stop_k[p_i] = k; stop_v[p_i] = v[:, tidx[il]].clone()
            rm = ~tm
            if bool(rm.any()):
                rc = act[rm]; r_lo, r_hi = _radau_step_bounds(_build_jacobi(alpha, beta, k, rc), beta[t, rc], znorm2[rc], term_tol, Lam, upper_radau=True)
                conv = (r_hi - r_lo) <= quad_tol * znorm2[rc]; fin = conv | (t == j - 1)
                if t == j - 1: stalled += int((~conv).sum().item())
                if bool(fin.any()):
                    fc = rc[fin]; lower[fc], upper[fc], done[fc] = r_lo[fin], r_hi[fin], True
                    rm_idx = rm.nonzero(as_tuple=False).flatten()[fin]
                    for il, p_i in enumerate(fc.tolist()): stop_k[p_i] = k; stop_v[p_i] = v[:, rm_idx[il]].clone()
                keep = rm.nonzero(as_tuple=False).flatten()[~fin]
                if keep.numel() > 0:
                    kc = act[keep]; q_prev[:, kc] = q[:, kc]; q[:, kc] = v[:, keep] / b_t[keep].clamp_min(1e-300).unsqueeze(0)
        else:
            T_all = _build_jacobi(alpha, beta, k, act)
            r_lo, r_hi = _radau_step_bounds(T_all, b_t, znorm2[act], term_tol, Lam, upper_radau=True)
            c_lo, c_hi, step_recs = r_lo.clone(), r_hi.clone(), []
            for il, p_i in enumerate(act.tolist()):
                sr = sec356_from_mats(V_hist[:k, :, p_i].T, XV_hist[:k, :, p_i].T, T_all[il], v[:, il], float(b_t[il]), float(znorm2[p_i]))
                step_recs.append(sr)
                if sr["applicable_inf" if inflate_phi else "applicable"]:
                    rl, rh = float(r_lo[il]), float(r_hi[il])
                    slo, shi = (sr["lo_ov_inf"], sr["hi_ov_inf"]) if inflate_phi else (sr["lo_ov"], sr["hi_ov"])
                    if not (math.isfinite(rl) and math.isfinite(rh)) or max(rl, slo) > min(rh, shi):
                        radau_excl += 1; c_lo[il], c_hi[il] = slo, shi
                    else: c_lo[il], c_hi[il] = max(rl, slo), min(rh, shi)
            conv = (c_hi - c_lo) <= quad_tol * znorm2[act]; fin = conv | (t == j - 1)
            if t == j - 1: stalled += int((~conv).sum().item())
            for il, p_i in enumerate(act.tolist()):
                if bool(fin[il]):
                    lower[p_i], upper[p_i], done[p_i] = c_lo[il], c_hi[il], True; stop_k[p_i] = k; recs[p_i] = step_recs[il]
            keep = (~fin).nonzero(as_tuple=False).flatten()
            if keep.numel() > 0:
                kc = act[keep]; q_prev[:, kc] = q[:, kc]; q[:, kc] = v[:, keep] / b_t[keep].clamp_min(1e-300).unsqueeze(0)
    if mode == "P" and diag:
        for p_i in range(B):
            k = stop_k[p_i]
            if k == 0: continue
            Vp = V_hist[:k, :, p_i].T; XVp = Vp + inv_s2 * (U @ (U.T @ Vp)); diag_mv += k
            Tp = _build_jacobi(alpha, beta, k, torch.tensor([p_i]))[0]
            recs[p_i] = sec356_from_mats(Vp, XVp, Tp, stop_v[p_i], float(beta[k - 1, p_i]), float(znorm2[p_i]))
            if capture_b2 is not None and not capture_b2 and recs[p_i]["applicable_inf"] and float(lower[p_i]) > float(upper[p_i]) + 1e-12 * max(1.0, abs(float(lower[p_i])), abs(float(upper[p_i]))):
                capture_b2.update({"U": U.clone(), "inv_s2": inv_s2, "V": Vp.clone(), "T_H": Tp.clone(), "v_unnorm": stop_v[p_i].clone(), "beta": float(beta[k - 1, p_i]), "M": float(znorm2[p_i]), "f64": recs[p_i]})
    return lower, upper, mv, diag_mv, stalled, radau_excl, recs

def check_o3(cap: dict) -> dict:
    mp.mp.dps = 50
    U, inv_s2, V, T_H, vu, beta, M = cap["U"], cap["inv_s2"], cap["V"], cap["T_H"], cap["v_unnorm"], cap["beta"], cap["M"]
    n, k = V.shape
    U_m, V_m, T_m = mp.matrix(U.tolist()), mp.matrix(V.tolist()), mp.matrix((T_H + torch.eye(k, dtype=torch.float64)).tolist())
    vu_m, b_m, M_m = mp.matrix([[x] for x in vu.tolist()]), mp.mpf(beta), mp.mpf(M)
    evS, QS = mp.eigh(V_m.T * V_m); om = max(abs(e - 1) for e in evS)
    F_m = V_m + mp.mpf(inv_s2) * (U_m * (U_m.T * V_m)) - V_m * T_m
    for r in range(n): F_m[r, k - 1] -= vu_m[r, 0]
    ph = mp.sqrt(max(mp.eigh(F_m.T * F_m)[0]))
    vh_m = vu_m / b_m if b_m > 0 else mp.matrix(n, 1)
    vh_n, Vtv = mp.sqrt(sum(vh_m[r, 0] ** 2 for r in range(n))), V_m.T * vh_m
    Utv_n = mp.sqrt(sum((sum(QS[r, j] * Vtv[r, 0] for r in range(k)) ** 2) / evS[j] for j in range(k)))
    evT, QT = mp.eigh(T_m); a, nT, nlT = min(evT), max(abs(e) for e in evT), max(abs(mp.log(e)) for e in evT)
    G = M_m * sum((QT[0, j] ** 2) * mp.log(evT[j]) for j in range(k))
    rt = mp.sqrt(1 - om); d, c = om / (1 + rt), 1 / rt; r0 = c * (abs(b_m) * vh_n + ph)
    L_p = M_m * ((2 * c * d * nT + r0) / min(mp.mpf(1), a) + 2 * d * nlT)
    L_o = M_m * ((2 * c * d * nT + c * (abs(b_m) * Utv_n + ph)) / min(mp.mpf(1), a) + 2 * d * nlT)
    tail, f64 = mp.mpf("0.5") * M_m * r0 * r0, cap["f64"]
    om_tol, om_err = mp.mpf(k * n) * mp.power(2, -53), abs(om - mp.mpf(f64["omega"]))
    ph_err, ph_sc = abs(ph - mp.mpf(f64["phi"])), float(abs(ph - mp.mpf(f64["phi"])) / nT)
    mp_b = {"plain": (G - L_p - tail, G + L_p), "ov": (G - L_o - tail, G + L_o)}
    enc = {}
    for tag, (lo_m, hi_m) in mp_b.items():
        lo_i, hi_i = mp.mpf(f64[f"lo_{tag}_inf"]), mp.mpf(f64[f"hi_{tag}_inf"])
        sl_l, sl_h = mp.mpf("1e-12") * max(mp.mpf(1), abs(lo_m)), mp.mpf("1e-12") * max(mp.mpf(1), abs(hi_m))
        enc[tag] = {"lo_ok": bool(lo_i <= lo_m + sl_l), "hi_ok": bool(hi_i >= hi_m - sl_h),
                    "lo_margin": float(lo_m - lo_i), "hi_margin": float(hi_i - hi_m), "lo_mp": float(lo_m), "hi_mp": float(hi_m)}
    ok = bool(om_err <= om_tol and ph_sc <= 1e-14 and all(e["lo_ok"] and e["hi_ok"] for e in enc.values()))
    return {"pass": ok, "k": k, "n": n, "omega_f64": f64["omega"], "omega_inf": f64["omega_inf"], "omega_mp": float(om),
            "omega_abs_err": float(om_err), "omega_tol": float(om_tol), "phi_f64": f64["phi"], "phi_mp": float(ph),
            "phi_abs_err": float(ph_err), "phi_over_normT": ph_sc, "normT": float(nT), "enclosure": enc}

def eval_mode(mode: str, ref_2567: dict, *, diag: bool = True, capture_b2: dict | None = None, inflate_phi: bool = False):
    rows, b2_inv, o2_viol, o2_checked, w_key = [], [], [], 0, ("w_ov_inf" if inflate_phi else "w_ov")
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2, k_sel, q_idx = U.shape[0], U.shape[1], 1.0 / s2, int(w0.sum()), r_list.index(4)
        sel, unsel, col_n2 = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten(), U.square().sum(dim=0)
        U_A, lam_A = U[:, sel], inv_s2 * float((w0 * col_n2).sum())
        ev_A, V_A = torch.linalg.eigh(inv_s2 * (U_A @ U_A.T))
        Z = torch.randint(0, 2, (n, N_PROBES), generator=torch.Generator().manual_seed(PROBE_SEED), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        tr_A = ((V_A.T @ Z).square() * torch.log1p(ev_A.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
        A_res = {eps: run_lanczos(U_A, inv_s2, Z, lam_A, (eps / 16.0) / n, mode, diag=diag, capture_b2=(capture_b2 if bname == "B2" else None), inflate_phi=inflate_phi) for eps in EPS_LIST}
        acc = {eps: {"mv_Q": 0, "diag_mv": N_NEIGHBORS * A_res[eps][3], "stalled": N_NEIGHBORS * A_res[eps][4], "radau_excl": N_NEIGHBORS * A_res[eps][5],
                     "comp_inv": 0, "pair_inv": 0, "comp_cv": 0, "pair_cv": 0, "comp_wf": 0, "pair_wf": 0, "w_ratios": []} for eps in EPS_LIST}
        def chk_rec(rec, tr, lo, hi, tag, eps, p_i, lam):
            nonlocal o2_checked
            if rec is None: return
            if rec["applicable_inf"]:
                o2_checked += 1; tol = 1e-9 * max(1.0, abs(tr))
                if any(tr < rec[f"lo_{k}"] - tol or tr > rec[f"hi_{k}"] + tol for k in ("plain_inf", "ov_inf")):
                    o2_viol.append({"mode": mode, "inflate_phi": inflate_phi, "base": bname, "tag": tag, "eps": eps, "probe": p_i, "truth": tr, **rec})
            if mode == "P" and bname == "B2" and lo > hi + 1e-12 * max(1.0, abs(lo), abs(hi)):
                tol = 1e-9 * max(1.0, abs(tr))
                b2_inv.append({"tag": tag, "eps": eps, "probe": p_i, "omega": rec["omega"], "omega_inf": rec["omega_inf"], "beta_over_lam": rec["beta"] / lam, "applicable": rec["applicable"],
                               "applicable_inf": rec["applicable_inf"], "w_plain": rec.get("w_plain"), "w_ov": rec.get("w_ov"), "w_ov_inf": rec.get("w_ov_inf"),
                               "ov_contains": (rec["lo_ov"] - tol <= tr <= rec["hi_ov"] + tol) if rec["applicable"] else None,
                               "ov_inf_contains": (rec["lo_ov_inf"] - tol <= tr <= rec["hi_ov_inf"] + tol) if rec["applicable_inf"] else None})
        for eps in EPS_LIST:
            eta, (lo_A, hi_A, _, _, _, _, rA) = eps / 16.0, A_res[eps]
            for p_i, (a, b, t) in enumerate(zip(lo_A.tolist(), hi_A.tolist(), tr_A.tolist())):
                ci, wf, cv = tally(a, b, t, eta)
                acc[eps]["comp_inv"] += N_NEIGHBORS * ci; acc[eps]["comp_wf"] += N_NEIGHBORS * wf; acc[eps]["comp_cv"] += N_NEIGHBORS * cv
                chk_rec(rA[p_i], t, a, b, "A", eps, p_i, lam_A)
                if rA[p_i] and rA[p_i]["applicable_inf" if inflate_phi else "applicable"]: acc[eps]["w_ratios"].append(rA[p_i][w_key] / eta)
        for j in range(1, N_NEIGHBORS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            wj = w0.clone(); wj[sel[torch.randperm(k_sel, generator=g)[:4]]] = 0.0; wj[unsel[torch.randperm(m - k_sel, generator=g)[:4]]] = 1.0
            U_Q, lam_Q = U[:, torch.nonzero(wj).flatten()], inv_s2 * float((wj * col_n2).sum())
            ev_Q, V_Q = torch.linalg.eigh(inv_s2 * (U_Q @ U_Q.T)); tr_Q = ((V_Q.T @ Z).square() * torch.log1p(ev_Q.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
            for eps in EPS_LIST:
                eta, (lo_A, hi_A, _, _, _, _, _), st = eps / 16.0, A_res[eps], acc[eps]
                lo_Q, hi_Q, mv_Q, dmv_Q, stl_Q, rex_Q, rQ = run_lanczos(U_Q, inv_s2, Z, lam_Q, eta / n, mode, diag=diag, capture_b2=(capture_b2 if bname == "B2" else None), inflate_phi=inflate_phi)
                st["mv_Q"] += mv_Q; st["diag_mv"] += dmv_Q; st["stalled"] += stl_Q; st["radau_excl"] += rex_Q
                for p_i in range(N_PROBES):
                    a, b, tq, ta = float(lo_Q[p_i]), float(hi_Q[p_i]), float(tr_Q[p_i]), float(tr_A[p_i])
                    ci, cwf, ccv = tally(a, b, tq, eta); pi, pwf, pcv = tally(a - float(hi_A[p_i]), b - float(lo_A[p_i]), tq - ta, 2.0 * eta)
                    st["comp_inv"] += ci; st["comp_wf"] += cwf; st["comp_cv"] += ccv; st["pair_inv"] += pi; st["pair_wf"] += pwf; st["pair_cv"] += pcv
                    chk_rec(rQ[p_i], tq, a, b, f"Q{j}", eps, p_i, lam_Q)
                    if rQ[p_i] and rQ[p_i]["applicable_inf" if inflate_phi else "applicable"]: st["w_ratios"].append(rQ[p_i][w_key] / eta)
        for eps in EPS_LIST:
            st, ref = acc[eps], ref_2567[(bname, eps)]; prim = N_NEIGHBORS * A_res[eps][2] + st["mv_Q"]; wr = st.pop("w_ratios")
            rows.append({"base": bname, "eps": eps, "matvecs_primary": prim, "matvecs_ref_2567": ref, "ratio_to_2567": prim / ref, **st,
                         "w_ratio_med": statistics.median(wr) if wr else None, "w_ratio_max": max(wr) if wr else None})
    return rows, b2_inv, o2_viol, o2_checked

def main():
    t0, c0 = time.perf_counter(), time.process_time()
    ref_2567 = {(r["base"], r["eps"]): int(r["matvecs_primary"]) for r in json.loads((ROOT / "reports/p8-l05-library-adaptive/results.json").read_text(encoding="utf-8"))["rows"]}
    ref_2579 = {(r["base"], r["eps"]): r for r in json.loads((ROOT / "reports/p8-l05-library-ordering/results.json").read_text(encoding="utf-8"))["F1_prime"]}
    cap: dict = {}
    p_nodiag, _, _, _ = eval_mode("P", ref_2567, diag=False)
    p_rows, b2_inv, v_p, n_p = eval_mode("P", ref_2567, diag=True, capture_b2=cap)
    r1_rows, _, v_r1, n_r1 = eval_mode("R1", ref_2567, diag=True, inflate_phi=False)
    r1_inf_rows, _, v_r1i, n_r1i = eval_mode("R1", ref_2567, diag=True, inflate_phi=True)
    o1_ok = all(r["matvecs_primary"] == ref_2579[(r["base"], r["eps"])]["matvecs_primary"] and r["comp_inv"] == ref_2579[(r["base"], r["eps"])]["comp_inv"] and r["pair_inv"] == ref_2579[(r["base"], r["eps"])]["pair_inv"] for r in p_nodiag if r["base"] != "B2")
    o2 = {"pass": len(v_p) == 0 and len(v_r1) == 0 and len(v_r1i) == 0, "checked_P": n_p, "checked_R1": n_r1, "checked_R1_inf": n_r1i, "violations": v_p + v_r1 + v_r1i}
    o3 = check_o3(cap) if cap else {"pass": False, "reason": "no_b2_capture"}
    r1_clean = all(r["comp_inv"] == 0 and r["pair_inv"] == 0 and r["comp_cv"] == 0 and r["pair_cv"] == 0 for r in r1_inf_rows)
    r1_fast = all(r["ratio_to_2567"] <= 1.25 for r in r1_inf_rows)
    dec = "FIX-GO" if (r1_clean and r1_fast and o1_ok and o2["pass"] and o3["pass"]) else ("FIX-COSTLY" if (r1_clean and o1_ok and o2["pass"] and o3["pass"]) else "NO-FIX")
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__, "mpmath": mp.__version__},
           "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "seeds": {"probes": PROBE_SEED, "swaps": "100000+10000*f+1000*q+j"},
           "oracles": {"O1": {"pass": o1_ok, "b2_nodiag": [r for r in p_nodiag if r["base"] == "B2"]}, "O2": o2, "O3": o3},
           "P_rows": p_rows, "R1_rows": r1_rows, "R1_inf_rows": r1_inf_rows, "b2_inverted_P": b2_inv, "decision": dec}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": dec, "O1": o1_ok, "O2": o2["pass"], "O3": o3["pass"], "b2_inv": len(b2_inv), "wall_sec": out["wall_sec"], "cpu_sec": out["cpu_sec"]}, indent=2))

if __name__ == "__main__":
    main()
