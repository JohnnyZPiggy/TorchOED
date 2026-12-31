"""P8 / L05 probe: §361 local resolvent bracket on plain Lanczos vs R1_inf (#2645)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from pathlib import Path
import mpmath as mp
import torch

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("r2612", ROOT / "reports/p8-l05-lanczos-residual-certificate/probe.py")
r2612 = importlib.util.module_from_spec(_s); _s.loader.exec_module(r2612)
make_base, EPS_LIST, N_NEIGHBORS, N_PROBES, PROBE_SEED, tally = r2612.make_base, r2612.EPS_LIST, r2612.N_NEIGHBORS, r2612.N_PROBES, r2612.PROBE_SEED, r2612.tally
_build_jacobi, _radau_step_bounds = r2612._build_jacobi, r2612._radau_step_bounds


def sec361_bracket(V: torch.Tensor, XV: torch.Tensor, T: torch.Tensor, M: float) -> dict | None:
    k = T.shape[0]; th, Y = torch.linalg.eigh(T)
    if float(th[0]) <= 0.0: return None
    R = XV - V @ T; E = V.T @ V - torch.eye(k, dtype=torch.float64); E[0, 0] = 0.0
    a_v, g, VtR = Y[0], Y.T @ E[:, 0], V.T @ R
    P, Q = Y.T @ (0.5 * (VtR + VtR.T)) @ Y, Y.T @ (R.T @ R) @ Y
    a, b = torch.minimum(th[:, None], th[None, :]), torch.maximum(th[:, None], th[None, :])
    d = b - a; Imat = torch.where(a == b, 1.0 / a, torch.log1p(d / a) / torch.where(a == b, torch.ones_like(d), d))
    int_C = -float((a_v * g * th.log()).sum()) - float(a_v @ (P * Imat) @ a_v)
    int_B = float(a_v @ (Q * Imat) @ a_v); G_hat = float(M * (a_v.square() * th.log()).sum())
    return {"lo": G_hat - M * (int_C + int_B), "hi": G_hat - M * int_C, "width": M * int_B, "centre": G_hat - M * int_C}


def sec361_mp(X_m, V_m, T_m, M_m, *, impose_q: bool = True, old_rule: bool = False, eig=None) -> dict:
    n, k = V_m.rows, V_m.cols; V = V_m.copy()
    if impose_q:
        qn = mp.sqrt(sum(V[r, 0] ** 2 for r in range(n)))
        for r in range(n): V[r, 0] /= qn
    R = X_m * V - V * T_m; E = V.T * V - mp.eye(k); E[0, 0] = mp.mpf(0)
    th, Y = mp.eigh(T_m) if eig is None else eig
    a_v, g = [Y[0, j] for j in range(k)], [sum(Y[r, j] * E[r, 0] for r in range(k)) for j in range(k)]
    VtR = V.T * R; P, Q = Y.T * (mp.mpf("0.5") * (VtR + VtR.T)) * Y, Y.T * (R.T * R) * Y; th_max = max(th)
    def divd(x, y):
        if old_rule: return 1 / x if abs(x - y) <= mp.mpf("1e-14") * th_max else (mp.log(x) - mp.log(y)) / (x - y)
        a, b = (x, y) if x <= y else (y, x); return 1 / a if a == b else mp.log1p((b - a) / a) / (b - a)
    Imat = [[divd(th[j], th[l]) for l in range(k)] for j in range(k)]
    int_C = -sum(a_v[j] * g[j] * mp.log(th[j]) for j in range(k)) - sum(a_v[j] * a_v[l] * P[j, l] * Imat[j][l] for j in range(k) for l in range(k))
    int_B = sum(a_v[j] * a_v[l] * Q[j, l] * Imat[j][l] for j in range(k) for l in range(k))
    G_hat = M_m * sum((a_v[j] ** 2) * mp.log(th[j]) for j in range(k))
    return {"lo": G_hat - M_m * (int_C + int_B), "hi": G_hat - M_m * int_C, "width": M_m * int_B, "centre": G_hat - M_m * int_C}


def run_local(U: torch.Tensor, inv_s2: float, Z: torch.Tensor, Lam: float, quad_tol: float, variant: str):
    n, B = Z.shape; j = n; znorm2 = Z.square().sum(dim=0); znorm = znorm2.sqrt()
    q = torch.where(znorm.unsqueeze(0) > 0.0, Z / znorm.clamp_min(1e-300).unsqueeze(0), 0.0); q_prev = torch.zeros_like(q)
    need_h = variant != "Radau"; V_h, XV_h = (Z.new_zeros((j, n, B)), Z.new_zeros((j, n, B))) if need_h else (None, None)
    alpha, beta = Z.new_zeros((j, B)), Z.new_zeros((j, B))
    term_tol, done, mv, stalled, radau_excl = 1e-14 * Lam, (znorm == 0.0), 0, 0, 0
    lower, upper, stop_k = Z.new_zeros((B,)), Z.new_zeros((B,)), [0] * B
    for t in range(j):
        act = (~done).nonzero(as_tuple=False).flatten()
        if act.numel() == 0: break
        mv += int(act.numel()); q_act = q[:, act]
        if need_h: V_h[t, :, act] = q_act
        v_raw = inv_s2 * (U @ (U.T @ q_act))
        if need_h: XV_h[t, :, act] = q_act + v_raw
        v = v_raw - (beta[t - 1, act].unsqueeze(0) * q_prev[:, act] if t > 0 else 0.0)
        a_t = (q_act * v).sum(dim=0); alpha[t, act] = a_t; v = v - a_t.unsqueeze(0) * q_act
        b_t = v.norm(dim=0); beta[t, act] = b_t; k = t + 1
        if variant == "Radau":
            tm = b_t <= term_tol
            if bool(tm.any()):
                tc = act[tm]; ev, Ve = torch.linalg.eigh(_build_jacobi(alpha, beta, k, tc))
                lower[tc] = upper[tc] = znorm2[tc] * (Ve[:, 0, :].square() * torch.log1p(ev.clamp_min(0.0))).sum(dim=1); done[tc] = True
                for p_i in tc.tolist(): stop_k[p_i] = k
            rm = ~tm
            if bool(rm.any()):
                rc = act[rm]; r_lo, r_hi = _radau_step_bounds(_build_jacobi(alpha, beta, k, rc), beta[t, rc], znorm2[rc], term_tol, Lam, upper_radau=True)
                conv = (r_hi - r_lo) <= quad_tol * znorm2[rc]; fin = conv | (t == j - 1)
                if t == j - 1: stalled += int((~conv).sum().item())
                if bool(fin.any()):
                    fc = rc[fin]; lower[fc], upper[fc], done[fc] = r_lo[fin], r_hi[fin], True
                    for p_i in fc.tolist(): stop_k[p_i] = k
                keep = rm.nonzero(as_tuple=False).flatten()[~fin]
                if keep.numel() > 0: kc = act[keep]; q_prev[:, kc] = q[:, kc]; q[:, kc] = v[:, keep] / b_t[keep].clamp_min(1e-300).unsqueeze(0)
            continue
        T_all = _build_jacobi(alpha, beta, k, act); eye_k = torch.eye(k, dtype=torch.float64)
        if variant == "L_inter": r_lo, r_hi = _radau_step_bounds(T_all, b_t, znorm2[act], term_tol, Lam, upper_radau=True); c_lo, c_hi = r_lo.clone(), r_hi.clone()
        else: c_lo, c_hi = torch.full_like(b_t, -math.inf), torch.full_like(b_t, math.inf)
        for il, p_i in enumerate(act.tolist()):
            br = sec361_bracket(V_h[:k, :, p_i].T, XV_h[:k, :, p_i].T, T_all[il] + eye_k, float(znorm2[p_i]))
            if br is None: continue
            slo, shi = br["lo"], br["hi"]
            if variant == "L_inter":
                rl, rh = float(r_lo[il]), float(r_hi[il])
                if not (math.isfinite(rl) and math.isfinite(rh)) or max(rl, slo) > min(rh, shi): radau_excl += 1; c_lo[il], c_hi[il] = slo, shi
                else: c_lo[il], c_hi[il] = max(rl, slo), min(rh, shi)
            else: c_lo[il], c_hi[il] = slo, shi
        conv = (c_hi - c_lo) <= quad_tol * znorm2[act]; fin = conv | (t == j - 1)
        if t == j - 1: stalled += int((~conv).sum().item())
        for il, p_i in enumerate(act.tolist()):
            if bool(fin[il]): lower[p_i], upper[p_i], done[p_i] = c_lo[il], c_hi[il], True; stop_k[p_i] = k
        keep = (~fin).nonzero(as_tuple=False).flatten()
        if keep.numel() > 0: kc = act[keep]; q_prev[:, kc] = q[:, kc]; q[:, kc] = v[:, keep] / b_t[keep].clamp_min(1e-300).unsqueeze(0)
    return lower, upper, mv, stalled, radau_excl, stop_k


def check_o2(cap: dict) -> dict:
    mp.mp.dps = 50; U, inv_s2, V, T_H, M = cap["U"], cap["inv_s2"], cap["V"], cap["T_H"], cap["M"]
    n, k = V.shape; T = T_H + torch.eye(k, dtype=torch.float64); f64 = sec361_bracket(V, V + inv_s2 * (U @ (U.T @ V)), T, M)
    U_m, V_m, T_m = mp.matrix(U.tolist()), mp.matrix(V.tolist()), mp.matrix(T.tolist())
    X_m = mp.eye(n) + mp.mpf(inv_s2) * (U_m * U_m.T); mres = sec361_mp(X_m, V_m, T_m, mp.mpf(M), impose_q=True)
    evX, VX = mp.eigh(X_m); q0 = V_m[:, 0]; q0 = q0 / mp.sqrt(sum(q0[r, 0] ** 2 for r in range(n)))
    proj = VX.T * q0; tau_m = mp.mpf(M) * sum((proj[i, 0] ** 2) * mp.log(evX[i]) for i in range(n))
    lo_d, hi_d, tol = abs(mp.mpf(f64["lo"]) - mres["lo"]), abs(mp.mpf(f64["hi"]) - mres["hi"]), mp.mpf("1e-12") * max(mp.mpf(1), abs(tau_m))
    return {"pass": bool(lo_d <= tol and hi_d <= tol and mres["lo"] <= tau_m <= mres["hi"]), "n": n, "k": k, "tau_mp": float(tau_m),
            "lo_diff": float(lo_d), "hi_diff": float(hi_d), "tol": float(tol), "width_f64": f64["width"], "width_mp": float(mres["width"]), "mp_contains_tau": bool(mres["lo"] <= tau_m <= mres["hi"])}


def check_o3() -> dict:
    T, V = torch.diag(torch.tensor([1.0, 10.0], dtype=torch.float64)), torch.diag(torch.tensor([1.0, 1.25], dtype=torch.float64))
    br = sec361_bracket(V, V @ T, T, 1.0)
    return {"pass": bool(br["width"] <= 1e-15 and abs(br["centre"]) <= 1e-15), "width": br["width"], "centre": br["centre"]}


def check_o3b() -> dict:
    mp.mp.dps = 80; a, b, c = mp.mpf(2), mp.mpf(2) + mp.mpf(1) / mp.mpf(2000000), mp.mpf(10 ** 8)
    Y = mp.matrix([[mp.mpf(3) / 5, mp.mpf(4) / 5, 0], [mp.mpf(4) / 5, -mp.mpf(3) / 5, 0], [0, 0, 1]])
    T_m = Y * mp.diag([a, b, c]) * Y.T; X_m, V_m = mp.zeros(4, 4), mp.zeros(4, 3)
    for i in range(3):
        V_m[i, i] = mp.mpf(1)
        for j in range(3): X_m[i, j] = T_m[i, j]
    X_m[1, 3] = X_m[3, 1] = mp.mpf(1); X_m[3, 3] = mp.mpf(2)
    w_new = sec361_mp(X_m, V_m, T_m, mp.mpf(1), impose_q=False, old_rule=False, eig=([a, b, c], Y))["width"]
    w_old = sec361_mp(X_m, V_m, T_m, mp.mpf(1), impose_q=False, old_rule=True, eig=([a, b, c], Y))["width"]
    w_exact = (mp.mpf(12) / 25) ** 2 * (1 / a + 1 / b - 2 * mp.log1p((b - a) / a) / (b - a)); rel_err = abs(w_new - w_exact) / abs(w_exact)
    T_f = torch.tensor([[float(T_m[i, j]) for j in range(3)] for i in range(3)], dtype=torch.float64); V_f = torch.eye(4, 3, dtype=torch.float64)
    X_f = torch.zeros((4, 4), dtype=torch.float64); X_f[:3, :3] = T_f; X_f[1, 3] = X_f[3, 1] = 1.0; X_f[3, 3] = 2.0
    return {"pass": bool(rel_err <= mp.mpf("1e-40") and w_new > 0 and abs(w_old) <= mp.mpf("1e-60")), "w_new_mp": mp.nstr(w_new, 50), "w_exact_mp": mp.nstr(w_exact, 50),
            "rel_err": float(rel_err), "w_old_mp": float(w_old), "w_f64": sec361_bracket(V_f, X_f @ V_f, T_f, 1.0)["width"]}


def check_o4() -> dict:
    n = 1000; g = torch.Generator().manual_seed(5); s = torch.linspace(1.0, 10.0, 8, dtype=torch.float64)
    Q_h, _ = torch.linalg.qr(torch.randn((n, 8), generator=g, dtype=torch.float64))
    z = (2 * torch.randint(0, 2, (n,), generator=g, dtype=torch.int8) - 1).to(torch.float64)
    M, tau = float(z.square().sum()), float(((Q_h.T @ z).square() * torch.log1p(s)).sum())
    q, q_prev = z / math.sqrt(M), torch.zeros_like(z)
    V_h, XV_h, al, be, rows = torch.zeros((40, n), dtype=torch.float64), torch.zeros((40, n), dtype=torch.float64), torch.zeros(40, dtype=torch.float64), torch.zeros(40, dtype=torch.float64), []
    for t in range(40):
        V_h[t] = q; v_raw = Q_h @ (s * (Q_h.T @ q)); XV_h[t] = q + v_raw
        v = v_raw - (be[t - 1] * q_prev if t > 0 else 0.0); al[t] = float(q @ v); v = v - al[t] * q; be[t] = float(v.norm()); k = t + 1
        if k in (9, 10, 12, 20, 40):
            Tk = torch.diag(al[:k] + 1.0) + (torch.diag(be[:k - 1], 1) + torch.diag(be[:k - 1], -1) if k > 1 else 0.0)
            br = sec361_bracket(V_h[:k].T, XV_h[:k].T, Tk, M); tol = 1e-9 * abs(tau)
            om = float((torch.linalg.eigvalsh(V_h[:k] @ V_h[:k].T) - 1.0).abs().max())
            rows.append({"k": k, "omega": om, "width": br["width"], "tol": tol, "width_lt_tol": br["width"] <= tol,
                         "strict_contains_tau": br["lo"] <= tau <= br["hi"], "contains_tau_tol": (br["lo"] - tol <= tau <= br["hi"] + tol), "centre_err": abs(br["centre"] - tau)})
        q_prev, q = q, v / max(float(be[t]), 1e-300)
    return {"pass": all(r["width_lt_tol"] and r["contains_tau_tol"] for r in rows), "tau": tau, "rows": rows}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    ref_2612 = {(r["base"], r["eps"]): int(r["matvecs_primary"]) for r in json.loads((ROOT / "reports/p8-l05-lanczos-residual-certificate/results.json").read_text(encoding="utf-8"))["R1_inf_rows"]}
    cap: dict = {}; variants = ("R1_inf", "L_inter", "L_only", "Radau"); res_rows = {v: [] for v in variants}; violations = []
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname); n, m, inv_s2, k_sel, q_idx = U.shape[0], U.shape[1], 1.0 / s2, int(w0.sum()), r_list.index(4)
        sel, unsel, col_n2 = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten(), U.square().sum(dim=0)
        U_A, lam_A = U[:, sel], inv_s2 * float((w0 * col_n2).sum()); ev_A, V_A = torch.linalg.eigh(inv_s2 * (U_A @ U_A.T))
        Z = torch.randint(0, 2, (n, N_PROBES), generator=torch.Generator().manual_seed(PROBE_SEED), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        tr_A = ((V_A.T @ Z).square() * torch.log1p(ev_A.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
        if bname == "B2" and not cap: r2612.run_lanczos(U_A, inv_s2, Z, lam_A, (EPS_LIST[0] / 16.0) / n, "P", diag=True, capture_b2=cap)
        neighs = []
        for j in range(1, N_NEIGHBORS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            wj = w0.clone(); wj[sel[torch.randperm(k_sel, generator=g)[:4]]] = 0.0; wj[unsel[torch.randperm(m - k_sel, generator=g)[:4]]] = 1.0
            U_Q, lam_Q = U[:, torch.nonzero(wj).flatten()], inv_s2 * float((wj * col_n2).sum()); ev_Q, V_Q = torch.linalg.eigh(inv_s2 * (U_Q @ U_Q.T))
            neighs.append((j, U_Q, lam_Q, ((V_Q.T @ Z).square() * torch.log1p(ev_Q.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)))
        for eps in EPS_LIST:
            eta, qtol, per_v = eps / 16.0, (eps / 16.0) / n, {}
            for vname in variants:
                tw0 = time.perf_counter()
                if vname == "R1_inf": lo_A, hi_A, mv_A, _, stl_A, rex_A, _ = r2612.run_lanczos(U_A, inv_s2, Z, lam_A, qtol, "R1", diag=False, inflate_phi=True); sk_A = [0] * N_PROBES
                else: lo_A, hi_A, mv_A, stl_A, rex_A, sk_A = run_local(U_A, inv_s2, Z, lam_A, qtol, vname)
                st = {"mv_Q": 0, "stalled": N_NEIGHBORS * stl_A, "radau_excl": N_NEIGHBORS * rex_A, "comp_inv": 0, "pair_inv": 0, "comp_cv": 0, "pair_cv": 0, "comp_wf": 0, "pair_wf": 0}
                sks = sk_A * N_NEIGHBORS
                for p_i, (a, b, t) in enumerate(zip(lo_A.tolist(), hi_A.tolist(), tr_A.tolist())):
                    ci, wf, cv = tally(a, b, t, eta); st["comp_inv"] += N_NEIGHBORS * ci; st["comp_wf"] += N_NEIGHBORS * wf; st["comp_cv"] += N_NEIGHBORS * cv
                    if (ci or cv) and vname in ("L_inter", "L_only"): violations.append({"variant": vname, "base": bname, "eps": eps, "tag": "A", "probe": p_i, "k": sk_A[p_i], "lo": a, "hi": b, "truth": t})
                for j, U_Q, lam_Q, tr_Q in neighs:
                    if vname == "R1_inf": lo_Q, hi_Q, mv_Q, _, stl_Q, rex_Q, _ = r2612.run_lanczos(U_Q, inv_s2, Z, lam_Q, qtol, "R1", diag=False, inflate_phi=True); sk_Q = [0] * N_PROBES
                    else: lo_Q, hi_Q, mv_Q, stl_Q, rex_Q, sk_Q = run_local(U_Q, inv_s2, Z, lam_Q, qtol, vname)
                    st["mv_Q"] += mv_Q; st["stalled"] += stl_Q; st["radau_excl"] += rex_Q; sks.extend(sk_Q)
                    for p_i in range(N_PROBES):
                        a, b, tq, ta = float(lo_Q[p_i]), float(hi_Q[p_i]), float(tr_Q[p_i]), float(tr_A[p_i])
                        ci, cwf, ccv = tally(a, b, tq, eta); pi, pwf, pcv = tally(a - float(hi_A[p_i]), b - float(lo_A[p_i]), tq - ta, 2.0 * eta)
                        st["comp_inv"] += ci; st["comp_wf"] += cwf; st["comp_cv"] += ccv; st["pair_inv"] += pi; st["pair_wf"] += pwf; st["pair_cv"] += pcv
                        if (ci or ccv or pi or pcv) and vname in ("L_inter", "L_only"): violations.append({"variant": vname, "base": bname, "eps": eps, "tag": f"Q{j}", "probe": p_i, "k": sk_Q[p_i], "lo": a, "hi": b, "truth": tq})
                wall = time.perf_counter() - tw0; prim = N_NEIGHBORS * mv_A + st["mv_Q"]
                per_v[vname] = {"base": bname, "eps": eps, "matvecs_primary": prim, "wall_sec": round(wall, 4), "wall_per_call_sec": round(wall / (1 + N_NEIGHBORS), 4),
                                "stop_k_med": statistics.median(sks) if vname != "R1_inf" else None, "stop_k_max": max(sks) if vname != "R1_inf" else None, "_sks": sks, **st}
            r1_mv, r1_w, rad_mv, rad_sks = per_v["R1_inf"]["matvecs_primary"], per_v["R1_inf"]["wall_sec"], per_v["Radau"]["matvecs_primary"], per_v["Radau"]["_sks"]
            for vname in variants:
                row = per_v[vname]; sks = row.pop("_sks"); row["ratio_to_R1_inf"] = row["matvecs_primary"] / r1_mv; row["wall_ratio_to_R1_inf"] = row["wall_sec"] / max(r1_w, 1e-9)
                if vname == "L_only": row["ratio_to_Radau"] = row["matvecs_primary"] / rad_mv; row["earlier_than_Radau"] = sum(1 for kl, kr in zip(sks, rad_sks) if kl < kr); row["total_components"] = len(sks)
                res_rows[vname].append(row)
    o1 = {"pass": all(r["matvecs_primary"] == ref_2612[(r["base"], r["eps"])] for r in res_rows["R1_inf"]),
          "diffs": [{**r, "ref_2612": ref_2612[(r["base"], r["eps"])]} for r in res_rows["R1_inf"] if r["matvecs_primary"] != ref_2612[(r["base"], r["eps"])]]}
    o2, o3, o3b, o4 = check_o2(cap), check_o3(), check_o3b(), check_o4()
    all_o = o1["pass"] and o2["pass"] and o3["pass"] and o3b["pass"] and o4["pass"]
    li_clean = all(r["comp_inv"] == 0 and r["pair_inv"] == 0 and r["comp_cv"] == 0 and r["pair_cv"] == 0 for r in res_rows["L_inter"])
    dec = "LOCAL-GO" if (li_clean and all(r["ratio_to_R1_inf"] <= 1.05 for r in res_rows["L_inter"]) and all_o) else ("LOCAL-SOUND" if (li_clean and all_o) else "NO-GO")
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__, "mpmath": mp.__version__},
           "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "seeds": {"probes": PROBE_SEED, "swaps": "100000+10000*f+1000*q+j", "o4": 5},
           "oracles": {"O1": o1, "O2": o2, "O3": o3, "O3b": o3b, "O4": o4},
           "rows": res_rows, "violations": violations[:200], "violations_total": len(violations), "decision": dec}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": dec, "O1": o1["pass"], "O2": o2["pass"], "O3": o3["pass"], "O3b": o3b["pass"], "O4": o4["pass"], "viol": len(violations), "wall_sec": out["wall_sec"], "cpu_sec": out["cpu_sec"]}, indent=2))


if __name__ == "__main__":
    main()
