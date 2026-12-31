"""P8 / L05 probe: diagnose B2 adaptive Radau inversions & evaluate A1 fixes F1'/F2' (#2573 + A1)."""
from __future__ import annotations

import importlib.util, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import _build_jacobi, _lanczos_logdet_quad_counts, _radau_step_bounds

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("r2567", ROOT / "reports/p8-l05-library-adaptive/probe.py")
_r2567 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_r2567)
make_base, EPS_LIST, N_NEIGHBORS, N_PROBES, PROBE_SEED = (
    _r2567.make_base, _r2567.EPS_LIST, _r2567.N_NEIGHBORS, _r2567.N_PROBES, _r2567.PROBE_SEED)


def lanczos_candidate(U: torch.Tensor, weights: torch.Tensor, inv_s2: float, Z: torch.Tensor,
                      lanczos_steps: int, Lam: float, quad_tol: float, *, dgks: bool):
    n, B = Z.shape
    j = min(lanczos_steps, n)
    znorm2 = Z.square().sum(dim=0)
    znorm = znorm2.sqrt()
    q = torch.where(znorm.unsqueeze(0) > 0.0, Z / znorm.clamp_min(1e-300).unsqueeze(0), 0.0)
    q_prev = torch.zeros_like(q)
    V_hist = Z.new_zeros((j, n, B)) if dgks else None
    alpha, beta = Z.new_zeros((j, B)), Z.new_zeros((j, B))
    term_tol, done, matvecs = 1e-14 * Lam, (znorm == 0.0), 0
    lower, upper, w_col = Z.new_zeros((B,)), Z.new_zeros((B,)), weights.unsqueeze(1)
    for t in range(j):
        act = (~done).nonzero(as_tuple=False).flatten()
        if act.numel() == 0: break
        matvecs += int(act.numel())
        q_act = q[:, act]
        if dgks: V_hist[t, :, act] = q_act
        v = inv_s2 * (U @ (w_col * (U.T @ q_act)))
        if dgks:
            a_t = (q_act * v).sum(dim=0); alpha[t, act] = a_t
            Vk = V_hist[: t + 1, :, act]
            v = v - torch.einsum("knb,kb->nb", Vk, torch.einsum("knb,nb->kb", Vk, v))
            v = v - torch.einsum("knb,kb->nb", Vk, torch.einsum("knb,nb->kb", Vk, v))
        else:
            if t > 0: v = v - beta[t - 1, act].unsqueeze(0) * q_prev[:, act]
            a_t = (q_act * v).sum(dim=0); alpha[t, act] = a_t
            v = v - a_t.unsqueeze(0) * q_act
        b_t = v.norm(dim=0); beta[t, act] = b_t; k = t + 1
        zero_m = b_t == 0.0
        if bool(zero_m.any()):
            zc = act[zero_m]; Tk = _build_jacobi(alpha, beta, k, zc); ev, V = torch.linalg.eigh(Tk)
            lower[zc] = upper[zc] = znorm2[zc] * (V[:, 0, :].square() * torch.log1p(ev.clamp_min(0.0))).sum(dim=1)
            done[zc] = True
        rem_m = ~zero_m
        if bool(rem_m.any()):
            rc = act[rem_m]; T = _build_jacobi(alpha, beta, k, rc)
            r_lo, r_hi = _radau_step_bounds(T, beta[t, rc], znorm2[rc], term_tol, Lam, upper_radau=True)
            ev, V = torch.linalg.eigh(T)
            g_vals = znorm2[rc] * (V[:, 0, :].square() * torch.log1p(ev.clamp_min(0.0))).sum(dim=1)
            res_lo = (g_vals - 0.5 * znorm2[rc] * beta[t, rc].square()).clamp_min(0.0)
            c_lo, c_hi = torch.maximum(r_lo, res_lo), torch.minimum(r_hi, g_vals)
            conv = (c_hi - c_lo) <= quad_tol * znorm2[rc]
            if t == j - 1:
                lower[rc], upper[rc], done[rc] = c_lo, c_hi, True
            else:
                if bool(conv.any()):
                    cc = rc[conv]; lower[cc], upper[cc], done[cc] = c_lo[conv], c_hi[conv], True
                keep = rem_m.nonzero(as_tuple=False).flatten()[~conv]
                if keep.numel() > 0:
                    kc = act[keep]; q_prev[:, kc] = q[:, kc]
                    q[:, kc] = v[:, keep] / b_t[keep].clamp_min(1e-300).unsqueeze(0)
    return lower, upper, matvecs


def diagnose_b2():
    U, w0, s2, r_list = make_base("B2")
    n, m, inv_s2, k_sel, q_idx = U.shape[0], U.shape[1], 1.0 / s2, int(w0.sum()), r_list.index(4)
    sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
    ones, col_n2 = torch.ones(k_sel, dtype=torch.float64), U.square().sum(dim=0)
    Z = torch.randint(0, 2, (n, N_PROBES), generator=torch.Generator().manual_seed(PROBE_SEED), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
    mats = [("A", U[:, sel], inv_s2 * float((w0 * col_n2).sum()))]
    for j in range(1, N_NEIGHBORS + 1):
        g = torch.Generator().manual_seed(100000 + 10000 * 1 + 1000 * q_idx + j)
        wj = w0.clone(); wj[sel[torch.randperm(k_sel, generator=g)[:4]]] = 0.0; wj[unsel[torch.randperm(m - k_sel, generator=g)[:4]]] = 1.0
        mats.append((f"Q{j}", U[:, torch.nonzero(wj).flatten()], inv_s2 * float((wj * col_n2).sum())))
    counts = {"near_breakdown": 0, "orth_loss": 0, "both": 0, "other": 0, "total_inverted": 0,
              "lo_above_truth": 0, "hi_below_truth": 0, "max_inv": 0.0, "max_wrong_err": 0.0, "first_sample": None}
    for tag, U_S, lam in mats:
        ev, V = torch.linalg.eigh(inv_s2 * (U_S @ U_S.T))
        truth = ((V.T @ Z).square() * torch.log1p(ev.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
        for eps in EPS_LIST:
            eta = eps / 16.0
            lo, hi, _ = _lanczos_logdet_quad_counts(U_S, ones, inv_s2, Z, n, lam, quad_tol=eta / n)
            for p in range(N_PROBES):
                a, b, tr = float(lo[p]), float(hi[p]), float(truth[p])
                if a <= b + 1e-12 * max(1.0, abs(a), abs(b)): continue
                _, _, kp = _lanczos_logdet_quad_counts(U_S, ones, inv_s2, Z[:, p:p+1], n, lam, quad_tol=eta / n)
                q, qp, Vb = Z[:, p] / Z[:, p].norm(), torch.zeros(n, dtype=torch.float64), []
                bk = 0.0
                for t in range(kp):
                    Vb.append(q); v = inv_s2 * (U_S @ (U_S.T @ q)) - (bk * qp if t > 0 else 0.0)
                    v = v - float(torch.dot(q, v)) * q; bk = float(v.norm()); qp, q = q, v / max(bk, 1e-300)
                Vm = torch.stack(Vb, dim=1); orth = float((Vm.T @ Vm - torch.eye(kp, dtype=torch.float64)).abs().max())
                nb, ol = (bk <= 1e-8 * lam), (orth > 1e-8)
                counts["total_inverted"] += 1
                counts["both" if (nb and ol) else ("near_breakdown" if nb else ("orth_loss" if ol else "other"))] += 1
                counts["max_inv"] = max(counts["max_inv"], a - b)
                lo_e, hi_e = max(0.0, a - tr), max(0.0, tr - b)
                if lo_e >= hi_e: counts["lo_above_truth"] += 1; counts["max_wrong_err"] = max(counts["max_wrong_err"], lo_e)
                else: counts["hi_below_truth"] += 1; counts["max_wrong_err"] = max(counts["max_wrong_err"], hi_e)
                if counts["first_sample"] is None and tag.startswith("Q"):
                    counts["first_sample"] = {"tag": tag, "eps": eps, "probe": p, "k": kp, "beta_over_lam": bk / lam, "orth_err": orth, "lo": a, "hi": b, "truth": tr}
    return counts


def eval_8_rows(dgks: bool, ref_2567: dict) -> list[dict]:
    rows = []
    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2, k_sel, q_idx = U.shape[0], U.shape[1], 1.0 / s2, int(w0.sum()), r_list.index(4)
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        ones, col_n2 = torch.ones(k_sel, dtype=torch.float64), U.square().sum(dim=0)
        U_A, lam_A = U[:, sel], inv_s2 * float((w0 * col_n2).sum())
        ev_A, V_A = torch.linalg.eigh(inv_s2 * (U_A @ U_A.T))
        Z = torch.randint(0, 2, (n, N_PROBES), generator=torch.Generator().manual_seed(PROBE_SEED), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        tr_A = ((V_A.T @ Z).square() * torch.log1p(ev_A.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
        A_res = {eps: lanczos_candidate(U_A, ones, inv_s2, Z, n, lam_A, (eps / 16.0) / n, dgks=dgks) for eps in EPS_LIST}
        acc = {eps: {"mv_Q": 0, "comp_inv": 0, "pair_inv": 0, "comp_cv": 0, "pair_cv": 0, "comp_wf": 0, "pair_wf": 0} for eps in EPS_LIST}
        for eps in EPS_LIST:
            eta, (lo_A, hi_A, _) = eps / 16.0, A_res[eps]
            ci = sum(1 for a, b in zip(lo_A.tolist(), hi_A.tolist()) if not (math.isfinite(a) and math.isfinite(b)) or a > b + 1e-12 * max(1.0, abs(a), abs(b)))
            wf = sum(1 for a, b in zip(lo_A.tolist(), hi_A.tolist()) if not (math.isfinite(a) and math.isfinite(b)) or (b - a) > eta + 1e-12 * max(1.0, abs(a), abs(b)))
            cv = sum(1 for a, b, t in zip(lo_A.tolist(), hi_A.tolist(), tr_A.tolist()) if t < a - 1e-9 * max(1.0, abs(t)) or t > b + 1e-9 * max(1.0, abs(t)))
            acc[eps]["comp_inv"] += N_NEIGHBORS * ci; acc[eps]["comp_wf"] += N_NEIGHBORS * wf; acc[eps]["comp_cv"] += N_NEIGHBORS * cv
        for j in range(1, N_NEIGHBORS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            wj = w0.clone(); wj[sel[torch.randperm(k_sel, generator=g)[:4]]] = 0.0; wj[unsel[torch.randperm(m - k_sel, generator=g)[:4]]] = 1.0
            U_Q, lam_Q = U[:, torch.nonzero(wj).flatten()], inv_s2 * float((wj * col_n2).sum())
            ev_Q, V_Q = torch.linalg.eigh(inv_s2 * (U_Q @ U_Q.T))
            tr_Q = ((V_Q.T @ Z).square() * torch.log1p(ev_Q.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
            for eps in EPS_LIST:
                eta, (lo_A, hi_A, _), st = eps / 16.0, A_res[eps], acc[eps]
                lo_Q, hi_Q, mv_Q = lanczos_candidate(U_Q, ones, inv_s2, Z, n, lam_Q, eta / n, dgks=dgks)
                st["mv_Q"] += mv_Q
                for p in range(N_PROBES):
                    a, b, tq, ta = float(lo_Q[p]), float(hi_Q[p]), float(tr_Q[p]), float(tr_A[p])
                    wt = 1e-12 * max(1.0, abs(a), abs(b))
                    if not (math.isfinite(a) and math.isfinite(b)) or a > b + wt: st["comp_inv"] += 1
                    if not (math.isfinite(a) and math.isfinite(b)) or (b - a) > eta + wt: st["comp_wf"] += 1
                    if tq < a - 1e-9 * max(1.0, abs(tq)) or tq > b + 1e-9 * max(1.0, abs(tq)): st["comp_cv"] += 1
                    plo, phi, td = a - float(hi_A[p]), b - float(lo_A[p]), tq - ta
                    pwt = 1e-12 * max(1.0, abs(plo), abs(phi))
                    if not (math.isfinite(plo) and math.isfinite(phi)) or plo > phi + pwt: st["pair_inv"] += 1
                    if not (math.isfinite(plo) and math.isfinite(phi)) or (phi - plo) > 2.0 * eta + pwt: st["pair_wf"] += 1
                    if td < plo - 1e-9 * max(1.0, abs(td)) or td > phi + 1e-9 * max(1.0, abs(td)): st["pair_cv"] += 1
        for eps in EPS_LIST:
            st, ref = acc[eps], ref_2567[(bname, eps)]
            prim = N_NEIGHBORS * A_res[eps][2] + st["mv_Q"]; ratio = prim / ref
            ok = (st["comp_inv"] == 0 and st["pair_inv"] == 0 and st["comp_cv"] == 0 and st["pair_cv"] == 0 and st["comp_wf"] == 0 and st["pair_wf"] == 0 and ratio <= 1.05)
            rows.append({"base": bname, "eps": eps, "matvecs_primary": prim, "matvecs_ref_2567": ref, "ratio_to_2567": ratio, **st, "row_pass": ok})
    return rows


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    r2567 = json.loads((ROOT / "reports/p8-l05-library-adaptive/results.json").read_text(encoding="utf-8"))
    ref_2567 = {(r["base"], r["eps"]): int(r["matvecs_primary"]) for r in r2567["rows"]}
    diag = diagnose_b2()
    f1p = eval_8_rows(False, ref_2567)
    f2p = eval_8_rows(True, ref_2567)
    decision = "FIX-F1'" if all(r["row_pass"] for r in f1p) else ("FIX-F2'" if all(r["row_pass"] for r in f2p) else "NO-FIX")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {"git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "part1_diagnosis": diag, "F1_prime": f1p, "F2_prime": f2p, "decision": decision}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} diag={diag['total_inverted']}(nb={diag['near_breakdown']},ol={diag['orth_loss']},both={diag['both']}) "
          f"F1'_pass={sum(r['row_pass'] for r in f1p)}/8 F2'_pass={sum(r['row_pass'] for r in f2p)}/8 wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
