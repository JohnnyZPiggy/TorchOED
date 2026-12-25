"""Gate §326 ∩ §328 ∩ §329 certified small-N regret ratio + Q4′ instances (#2324)."""
from __future__ import annotations
import importlib.util, json, math, platform, statistics, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]

_sp = importlib.util.spec_from_file_location("s328_run", REPO_ROOT / "reports/s-rq2-small-n-cert2/run.py")
s328 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(s328)
s326, OUT_DIR = s328.s326, Path(__file__).resolve().parent
PREV_328 = REPO_ROOT / "reports/s-rq2-small-n-cert2/results.json"
D2_BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else (1 << 18)
_EMPTY, _USE_329, _LAST_APP = 0, True, None

def _eval_cells_329(z, h, diag, prior, log_inv_pi):
    global _EMPTY, _LAST_APP
    K, D = int(diag.shape[0]), int(diag.shape[1])
    a, inv_d, log_pi = float(diag.min().item()), 1.0 / diag, -log_inv_pi
    log_ck = -0.5 * (D * math.log(2.0 * math.pi) + diag.log().sum(dim=1))
    r, z_inv = (math.sqrt(D) * 0.5) * h, z[:, None, :] * inv_d[None, :, :]
    v, e = (z_inv * z[:, None, :]).sum(dim=2), 2.0 * r[:, None] * z_inv.square().sum(dim=2).sqrt() + (r[:, None].square() / a)
    log_lk, log_uk = log_ck[None, :] - 0.5 * (v + e), log_ck[None, :] - 0.5 * (v - e).clamp_min(0.0)
    log_ml, log_mu = torch.logsumexp(log_pi[None, :] + log_lk, dim=1, keepdim=True), torch.logsumexp(log_pi[None, :] + log_uk, dim=1, keepdim=True)
    lk, uk, ml, mu = log_lk.exp(), log_uk.exp(), log_ml.exp(), log_mu.exp()
    pl, pu, cap = prior[None, :] * lk, prior[None, :] * uk, (prior[None, :] * uk * log_inv_pi[None, :]).sum(dim=1)
    gl, gu = log_lk - log_mu, log_uk - log_ml
    p1, p2, p3, p4 = pl * gl, pl * gu, pu * gl, pu * gu
    lo_326 = torch.where(torch.isfinite(lo_t := torch.minimum(torch.minimum(p1, p2), torch.minimum(p3, p4)).sum(dim=1).clamp_min(0.0)) & (lk > 0).all(dim=1), lo_t, torch.zeros_like(lo_t))
    hi_326 = torch.where(torch.isfinite(hi_t := torch.minimum(torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4)).sum(dim=1), cap).clamp_min(0.0)), hi_t, cap)
    norm_Ak = inv_d.amax(dim=1)
    Vk = z_inv.square().sum(dim=2).sqrt() + r[:, None] * norm_Ak[None, :]
    M_hess = (pu * torch.maximum(gl.abs(), gu.abs()) * (Vk.square() + norm_Ak[None, :])).sum(dim=1)
    for k in range(K):
        for j in range(k + 1, K):
            B_kj = inv_d[k] - inv_d[j]
            M_hess = M_hess + torch.exp(log_pi[k] + log_uk[:, k] + log_pi[j] + log_uk[:, j] - log_ml[:, 0]) * ((z * B_kj[None, :]).square().sum(dim=1).sqrt() + r * B_kj.abs().max()).square()
    log_fz = log_ck[None, :] - 0.5 * v
    gz = (prior[None, :] * log_fz.exp() * (log_fz - torch.logsumexp(log_pi[None, :] + log_fz, dim=1, keepdim=True))).sum(dim=1)
    rad, d_lo, d_hi = M_hess * (D / 24.0) * h.square(), torch.zeros_like(lk), torch.zeros_like(lk)
    lo_b, hi_b = (gz - rad).clamp_min(0.0), torch.minimum(gz + rad, cap).clamp_min(0.0)
    l_min, u_max, V_max, B_max = lk.amin(dim=1), uk.amax(dim=1), Vk.amax(dim=1), Vk.amax(dim=1).square() + norm_Ak.max()
    no_cross, a_min, D0_max, any_nonid = torch.ones(z.shape[0], dtype=torch.bool), torch.full_like(l_min, float("inf")), torch.zeros_like(l_min), False
    for k in range(K):
        for j in range(K):
            if k == j: continue
            B_kj = inv_d[k] - inv_d[j]
            Bz = z * B_kj[None, :]
            zBz, err = (Bz * z).sum(dim=1), 2.0 * r * Bz.square().sum(dim=1).sqrt() + r.square() * B_kj.abs().max()
            nu_lo, nu_hi = (log_ck[k] - log_ck[j]) - 0.5 * (zBz + err), (log_ck[k] - log_ck[j]) - 0.5 * (zBz - err)
            ex_lo, ex_hi, lj, uj = torch.expm1(nu_lo), torch.expm1(nu_hi), lk[:, j], uk[:, j]
            q1, q2, q3, q4 = lj * ex_lo, lj * ex_hi, uj * ex_lo, uj * ex_hi
            d_lo[:, k] = d_lo[:, k] + prior[j] * torch.minimum(torch.minimum(q1, q2), torch.minimum(q3, q4))
            d_hi[:, k] = d_hi[:, k] + prior[j] * torch.maximum(torch.maximum(q1, q2), torch.maximum(q3, q4))
            if _USE_329 and bool((diag[k] != diag[j]).any()):
                any_nonid, sep = True, (nu_lo > 0.0) | (nu_hi < 0.0)
                no_cross = no_cross & sep
                a_kj, s_kj = lj * torch.minimum(ex_lo.abs(), ex_hi.abs()), uj * torch.maximum(ex_lo.abs(), ex_hi.abs())
                a_min, D0_max = torch.where(sep, torch.minimum(a_min, a_kj), a_min), torch.where(sep & (a_kj > 0), torch.maximum(D0_max, s_kj / a_kj), D0_max)
    D_lo = torch.where((d_lo <= 0) & (d_hi >= 0), torch.zeros_like(d_lo), torch.minimum(d_lo.abs(), d_hi.abs()))
    J_u_lo, J_l_hi = s328._j_bounds((log_uk - log_ml).exp())[0], s328._j_bounds((log_lk - log_mu).exp())[1]
    lo_c, hi_c = (prior[None, :] * D_lo.square() * J_u_lo / mu).sum(dim=1), (prior[None, :] * torch.maximum(d_lo.abs(), d_hi.abs()).square() * J_l_hi / ml).sum(dim=1)
    ok_b, ok_c = torch.isfinite(lo_b) & torch.isfinite(hi_b) & (hi_b >= lo_b), torch.isfinite(lo_c) & torch.isfinite(hi_c) & (hi_c >= lo_c)
    lo, hi = torch.where(ok_b, torch.maximum(lo_326, lo_b), lo_326), torch.where(ok_b, torch.minimum(hi_326, hi_b), hi_326)
    lo, hi = torch.where(ok_c, torch.maximum(lo, lo_c), lo), torch.where(ok_c, torch.minimum(hi, hi_c), hi)
    if _USE_329:
        if not any_nonid: _LAST_APP = torch.ones(z.shape[0], dtype=torch.bool); return torch.zeros_like(lo), torch.zeros_like(hi)
        ok_a = no_cross & (l_min > 0.0) & (a_min > 0.0) & torch.isfinite(a_min) & torch.isfinite(D0_max)
        safe_a = torch.where(ok_a, a_min, torch.ones_like(a_min))
        R_c, T_c = 2.0 * u_max * V_max / safe_a, 2.0 * u_max * B_max / safe_a
        br = 4.0 * R_c.square() + 2.0 * math.sqrt(2.0) * T_c + 4.0 * math.sqrt(2.0) * R_c * V_max + B_max + 2.0 * V_max.square()
        e_rel = (u_max / torch.where(ok_a, l_min, torch.ones_like(l_min))) * D0_max.square() * br * (D / 24.0) * h.square()
        lo_d, hi_d = (gz * (1.0 - e_rel).clamp_min(0.0)).clamp_min(0.0), torch.minimum(gz * (1.0 + e_rel), cap).clamp_min(0.0)
        ok_d = ok_a & torch.isfinite(lo_d) & torch.isfinite(hi_d) & (hi_d >= lo_d)
        lo, hi, _LAST_APP = torch.where(ok_d, torch.maximum(lo, lo_d), lo), torch.where(ok_d, torch.minimum(hi, hi_d), hi), ok_a
    else: _LAST_APP = torch.zeros(z.shape[0], dtype=torch.bool)
    vol, lo_v = h.pow(D), lo.clamp_min(0.0)
    _EMPTY += int((hi < lo_v).sum().item())
    return vol * lo_v * (1.0 - 1e-12), vol * torch.maximum(hi, lo_v).clamp_min(0.0) * (1.0 + 1e-12)


def _enclose_track(diag, prior, H, pair_lo, budget, marks=()):
    D, b = int(diag.shape[1]), float(diag.max().item())
    R = max(math.sqrt(max(0.0, -2.0 * b * math.log(min(1.0, max(1e-6 * pair_lo, 1e-30) / (2.0 * D * H))))), math.sqrt(b) * 1e-3)
    tail, log_inv_pi, n0 = 2.0 * D * H * math.exp(-R * R / (2.0 * b)), -prior.log(), (64 if D == 1 else 8)
    step = 2.0 * R / n0
    g1 = torch.linspace(-R + 0.5 * step, R - 0.5 * step, n0, dtype=torch.float64)
    z, h = (g1[:, None] if D == 1 else torch.cartesian_prod(g1, g1)), torch.full((n0**D,), step, dtype=torch.float64)
    lo, hi = _eval_cells_329(z, h, diag, prior, log_inv_pi)
    app, offs = _LAST_APP.clone(), torch.tensor([[-0.25], [0.25]] if D == 1 else [[-0.25, -0.25], [-0.25, 0.25], [0.25, -0.25], [0.25, 0.25]], dtype=torch.float64)
    k_ch, m_rec, first_1e2 = offs.shape[0], {}, None
    while True:
        nc, slo, shi = int(z.shape[0]), float(lo.sum().item()), float(hi.sum().item()) + tail
        rw = (shi - slo) / slo if slo > 0.0 else float("inf")
        if first_1e2 is None and rw <= 1e-2: first_1e2 = nc
        for m in marks:
            if m not in m_rec and nc >= m: m_rec[m] = rw
        if nc >= budget or (not marks and slo > 0.0 and (shi - tail - slo) <= 1e-3 * slo): break
        room = (budget - nc) // (k_ch - 1)
        if room <= 0: break
        nb = min(room, max(1, min(4096, nc // 2)))
        if marks: nb = min(nb, max(1, (next((m for m in marks if m > nc), budget) - nc) // (k_ch - 1)))
        top = torch.topk(hi - lo, k=nb).indices
        if float((hi - lo)[top[0]].item()) <= 0.0: break
        keep = torch.ones(nc, dtype=torch.bool); keep[top] = False
        zc = (z[top][:, None, :] + h[top][:, None, None] * offs[None, :, :]).reshape(-1, D)
        lc, uc = _eval_cells_329(zc, (0.5 * h[top])[:, None].expand(-1, k_ch).reshape(-1), diag, prior, log_inv_pi)
        z, h = torch.cat((z[keep], zc), 0), torch.cat((h[keep], (0.5 * h[top])[:, None].expand(-1, k_ch).reshape(-1)), 0)
        lo, hi, app = torch.cat((lo[keep], lc), 0), torch.cat((hi[keep], uc), 0), torch.cat((app[keep], _LAST_APP), 0)
    return slo, shi, int(z.shape[0]), rw, int(app.sum().item()), m_rec, first_1e2

def main() -> None:
    global _EMPTY, _USE_329
    _EMPTY, _USE_329, prev, enc_all = 0, True, json.loads(PREV_328.read_text(encoding="utf-8")), []
    prev_map = {(x["family"], x["T"], x["d"], x["p"], x["N"]): x["rho_cert"] for x in prev["rows"]}
    def _wrap(diag, prior, H, pair_lo, budget):
        r = _enclose_track(diag, prior, H, pair_lo, budget)
        enc_all.append({"D": int(diag.shape[1]), "p": float(1.0 - prior[0].item()) * 0.5, "cells": r[2], "applied_329": r[4], "rel_width": r[3], "hit_budget": r[2] >= budget})
        return r[:4]
    s326.OUT_DIR, s326.D2_BUDGET, s326._eval_cells, s326._enclose = OUT_DIR, D2_BUDGET, _eval_cells_329, _wrap
    t0_w, t0_c = time.perf_counter(), time.process_time()
    s326.main()
    res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    rows = res["rows"]
    for x in rows: x["rho_2323"] = prev_map[(x["family"], x["T"], x["d"], x["p"], x["N"])]
    d2_prev_med, d2_med = prev["d2_nL_median_rel_width"], statistics.median(x["rel_width"] for x in res["enc_widths"] if x["D"] == 2)
    p1e4_prev, p1e4_med = prev["p1e4_median_rho_over_r"], statistics.median(x["rho_over_r"] for x in rows if abs(x["p"] - 1e-4) < 1e-12)
    d2_tot, d2_app = sum(x["cells"] for x in enc_all if x["D"] == 2), sum(x["applied_329"] for x in enc_all if x["D"] == 2)
    q4_out, marks, prior_q4 = {}, (1024, 4096, 16384, 65536), torch.tensor([1.0 - 2e-4, 1e-4, 1e-4], dtype=torch.float64)
    w_pair = (2.0 * prior_q4[:, None] * prior_q4[None, :] / (prior_q4[:, None] + prior_q4[None, :])).fill_diagonal_(0.0)
    H_q4 = float(-(prior_q4 * prior_q4.log()).sum().item())
    for label, d_list in [("i", [[1., 1.], [4., 4.], [1., 1.]]), ("ii", [[1., 1.], [4., 1.], [1., 1.]])]:
        diag = torch.tensor(d_list, dtype=torch.float64)
        _, c_b_t = s326._pairwise_divergences([[torch.diag(d)] for d in diag], 0.5)
        pl, q4_out[label] = float((w_pair * (1.0 - torch.exp(-c_b_t[:, :, 0])).square()).max().item()), {}
        for rname, flag in [("s328", False), ("s329", True)]:
            _USE_329 = flag
            ilo, ihi, nc, rw, na, mr, f1 = _enclose_track(diag, prior_q4, H_q4, pl, 1 << 16, marks=marks)
            q4_out[label][rname] = {"I_lo": ilo, "I_hi": ihi, "cells": nc, "applied_329": na, "rel_width": rw, "at_marks": {str(k): v for k, v in mr.items()}, "first_le_1e2": f1}
    _USE_329, ref_i = True, 1.5342055181e-4
    preds = {"P1": d2_med <= 0.5 * d2_prev_med, "P2": p1e4_med >= p1e4_prev + 0.05, "P3": (d2_app / d2_tot) >= 0.5 if d2_tot else False,
             "P4": all(x["rho_cert"] <= x["r_hat"] + 3.0 * x["se_r"] for x in rows) and all(x["rho_cert"] >= x["rho_2323"] - 1e-12 for x in rows),
             "P5": q4_out["ii"]["s329"]["first_le_1e2"] is not None}
    out = {"issue": 2324, "git_sha": s326.gmod._git_sha(REPO_ROOT), "d2_budget": D2_BUDGET, "cmd": " ".join(sys.argv),
           "env": {"cpu_model": s328._cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1},
           "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c, "empty_intersections": _EMPTY,
           "predictions": preds, "d2_prev_median_rel_width": d2_prev_med, "d2_nL_median_rel_width": d2_med,
           "p1e4_prev_median_rho_over_r": p1e4_prev, "p1e4_median_rho_over_r": p1e4_med,
           "d2_applied_329_cells": d2_app, "d2_total_final_cells": d2_tot, "d2_applied_329_frac": d2_app / d2_tot if d2_tot else 0.0,
           "q4_prime": q4_out, "q4_i_ref_mpmath": ref_i, "q4_i_contains_ref": {k: v["I_lo"] <= ref_i <= v["I_hi"] for k, v in q4_out["i"].items()},
           "lo_active": res["lo_active"], "hi_active": res["hi_active"], "sanity_violations": res["sanity_violations"],
           "enc_widths_nL": res["enc_widths"], "enc_widths_all": enc_all, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDS:", preds, f"empty={_EMPTY} d2_med={d2_med:.6f} p1e4_med={p1e4_med:.6f} app={d2_app}/{d2_tot} wall={out['total_wall_s']:.1f}s cpu={out['total_cpu_s']:.1f}s")

if __name__ == "__main__":
    main()
