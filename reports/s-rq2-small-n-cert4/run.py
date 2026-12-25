"""Gate §326 ∩ §328 ∩ §329 ∩ §330 certified small-N regret ratio + Q4′ (#2334)."""
from __future__ import annotations
import importlib.util, json, math, platform, statistics, sys, time
from pathlib import Path
import torch
REPO_ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]
_sp = importlib.util.spec_from_file_location("s329_run", REPO_ROOT / "reports/s-rq2-small-n-cert3/run.py")
s329 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(s329)
s328, s326, OUT_DIR = s329.s328, s329.s326, Path(__file__).resolve().parent
PREV_329, D2_BUDGET = REPO_ROOT / "reports/s-rq2-small-n-cert3/results.json", (int(sys.argv[1]) if len(sys.argv) > 1 else (1 << 14))
_EMPTY, _USE_330, _LAST_APP, _LAST_TIGHT = 0, True, None, None
def _cpu_model() -> str:
    p = Path("/proc/cpuinfo")
    return next((l.split(":", 1)[1].strip() for l in p.read_text().splitlines() if l.startswith("model name")), platform.processor()) if p.exists() else platform.processor()
def _gl_nd(n: int, D: int):
    j = torch.arange(1, n, dtype=torch.float64); b = j / (4.0 * j * j - 1.0).sqrt()
    x1, v = torch.linalg.eigh(torch.diag(b, 1) + torch.diag(b, -1)); w1 = 2.0 * v[0].square()
    return (x1[:, None], w1) if D == 1 else (torch.cartesian_prod(x1, x1), (w1[:, None] * w1[None, :]).reshape(-1))
_GL8, _GL16_2 = {1: _gl_nd(8, 1), 2: _gl_nd(8, 2)}, _gl_nd(16, 2)
def _H_Ha_Hc(a, c):
    t, inv_a = c / a - 1.0, 1.0 / a; small = t.abs() < 0.5; ts = torch.where(small, t, torch.zeros_like(t))
    phi, dphi, p, pp = torch.zeros_like(ts), torch.zeros_like(ts), torch.ones_like(ts), torch.zeros_like(ts)
    for n in range(33):
        cn = 1.0 / ((n + 1) * (n + 2)); phi = phi + cn * p
        if n: dphi = dphi - cn * n * pp
        pp, p = p, -p * ts
    cm, lr = c - a, torch.log(c / a); cms = torch.where(small, torch.ones_like(cm), cm)
    H = torch.where(small, phi * inv_a, (c * lr - cm) / cms.square())
    Hc = torch.where(small, dphi * inv_a.square(), (2.0 * cm - (c + a) * lr) / cms.pow(3))
    return H, torch.where(small, -(phi + (1.0 + ts) * dphi) * inv_a.square(), -(H + c * Hc) * inv_a), Hc
def _gl_moments(z, h, inv_d, lck, prior, gl):
    pts, wts = gl; D, K = z.shape[1], inv_d.shape[0]
    x = 0.5 * h[:, None, None] * pts[None, :, :]; y2 = (z[:, None, :] + x).square()
    log_fz = lck[None, :] - 0.5 * (z[:, None, :].square() * inv_d[None, :, :]).sum(dim=2); sc = log_fz.amax(dim=1)
    f_sc = ((lck[None, None, :] - 0.5 * torch.einsum("bqd,kd->bqk", y2, inv_d)) - sc[:, None, None]).clamp_max(700.0).exp()
    d_sc = torch.zeros_like(f_sc)
    for k in range(K):
        for j in range(K):
            if k == j: continue
            nu = (lck[k] - lck[j]) - 0.5 * (y2 * (inv_d[k] - inv_d[j])[None, None, :]).sum(dim=2)
            d_sc[:, :, k] = d_sc[:, :, k] + prior[j] * torch.where(nu <= 100.0, f_sc[:, :, j] * torch.expm1(nu.clamp_max(100.0)), f_sc[:, :, k] - f_sc[:, :, j])
    wq, d2 = wts[None, :] * (0.5 * h[:, None]).pow(D), d_sc.square()
    return (wq[:, :, None] * d2).sum(dim=1), torch.einsum("bq,bqk,bqd->bkd", wq, d2, x), sc, (log_fz - sc[:, None]).exp()
def _s330_interval(z, h, diag, prior, gl):
    inv_d, D = 1.0 / diag, int(diag.shape[1]); lck = -0.5 * (D * math.log(2.0 * math.pi) + diag.log().sum(dim=1))
    Dk, Mk, sc, fz = _gl_moments(z, h, inv_d, lck, prior, gl); mz = (prior[None, :] * fz).sum(dim=1)
    r, A = (math.sqrt(D) * 0.5) * h, float(inv_d.max().item()); G = A * (z.square().sum(dim=1).sqrt() + r); Gr = G * r
    delta = Gr.exp() * (A + 2.0 * G.square()) * (0.5 * r.square()); H, Ha, Hc = _H_Ha_Hc(mz[:, None].expand_as(fz), fz)
    gf = -fz[:, :, None] * (inv_d[None, :, :] * z[:, None, :]); gm = (prior[None, :, None] * gf).sum(dim=1, keepdim=True)
    W = (prior[None, :] * Dk * H).sum(dim=1); T = W + (prior[None, :] * (Mk * (Ha[:, :, None] * gm + Hc[:, :, None] * gf)).sum(dim=2)).sum(dim=1)
    eGr, es = torch.exp(Gr), torch.exp(sc)
    lo, hi = torch.maximum(W / eGr, T - delta * W).clamp_min(0.0), torch.minimum(W * eGr, T + delta * W).clamp_min(0.0)
    return torch.isfinite(lo) & torch.isfinite(hi) & (hi >= lo) & (mz > 0) & torch.isfinite(es) & (es > 0), lo * es, hi * es
def _eval_cells_330(z, h, diag, prior, lip):
    global _EMPTY, _LAST_APP, _LAST_TIGHT
    pe = s329._EMPTY; lp, hp = s329._eval_cells_329(z, h, diag, prior, lip); _LAST_APP = s329._LAST_APP
    if not _USE_330: _LAST_TIGHT = torch.zeros(z.shape[0], dtype=torch.bool); return lp, hp
    ok, l3, h3 = _s330_interval(z, h, diag, prior, _GL8[int(diag.shape[1])]); l3w, h3w = l3 * (1.0 - 1e-12), h3 * (1.0 + 1e-12)
    _LAST_TIGHT = ok & ((h3w - l3w) < (hp - lp))
    lo, hi = torch.where(ok, torch.maximum(lp, l3w), lp), torch.where(ok, torch.minimum(hp, h3w), hp)
    _EMPTY += int((hi < lo).sum().item()) + (s329._EMPTY - pe); s329._EMPTY = pe; return lo, torch.maximum(hi, lo)
def _enclose_track(diag, prior, H, pair_lo, budget, marks=()):
    D, b = int(diag.shape[1]), float(diag.max().item())
    R = max(math.sqrt(max(0.0, -2.0 * b * math.log(min(1.0, max(1e-6 * pair_lo, 1e-30) / (2.0 * D * H))))), math.sqrt(b) * 1e-3)
    tail, lip, n0 = 2.0 * D * H * math.exp(-R * R / (2.0 * b)), -prior.log(), (64 if D == 1 else 8)
    step = 2.0 * R / n0; g1 = torch.linspace(-R + 0.5 * step, R - 0.5 * step, n0, dtype=torch.float64)
    z, h = (g1[:, None] if D == 1 else torch.cartesian_prod(g1, g1)), torch.full((n0**D,), step, dtype=torch.float64)
    lo, hi = _eval_cells_330(z, h, diag, prior, lip); app, tight = _LAST_APP.clone(), _LAST_TIGHT.clone()
    offs = torch.tensor([[-0.25], [0.25]] if D == 1 else [[-0.25, -0.25], [-0.25, 0.25], [0.25, -0.25], [0.25, 0.25]], dtype=torch.float64)
    kc, mr, f1 = offs.shape[0], {}, None
    while True:
        nc, slo, shi = int(z.shape[0]), float(lo.sum().item()), float(hi.sum().item()) + tail
        rw = (shi - slo) / slo if slo > 0.0 else float("inf")
        if f1 is None and rw <= 1e-2: f1 = nc
        for m in marks:
            if m not in mr and nc >= m: mr[m] = rw
        if nc >= budget or (not marks and slo > 0.0 and (shi - tail - slo) <= 1e-3 * slo) or (room := (budget - nc) // (kc - 1)) <= 0: break
        nb = min(room, max(1, min(4096, nc // 2)))
        if marks: nb = min(nb, max(1, (next((m for m in marks if m > nc), budget) - nc) // (kc - 1)))
        top = torch.topk(hi - lo, k=nb).indices
        if float((hi - lo)[top[0]].item()) <= 0.0: break
        keep = torch.ones(nc, dtype=torch.bool); keep[top] = False
        zc, hc = (z[top][:, None, :] + h[top][:, None, None] * offs[None, :, :]).reshape(-1, D), (0.5 * h[top])[:, None].expand(-1, kc).reshape(-1)
        lc, uc = _eval_cells_330(zc, hc, diag, prior, lip)
        z, h, lo, hi = torch.cat((z[keep], zc), 0), torch.cat((h[keep], hc), 0), torch.cat((lo[keep], lc), 0), torch.cat((hi[keep], uc), 0)
        app, tight = torch.cat((app[keep], _LAST_APP), 0), torch.cat((tight[keep], _LAST_TIGHT), 0)
    return slo, shi, int(z.shape[0]), rw, int(app.sum().item()), int(tight.sum().item()), mr, f1
def _checks():
    g, max_rel, max_norm, max_gl, n_ok = torch.Generator().manual_seed(2330), 0.0, 0.0, 0.0, 0
    while n_ok < 1000:
        diag = torch.exp(torch.empty(3, 2).uniform_(-2.0, 2.0, generator=g)).to(torch.float64); inv_d = 1.0 / diag
        lck = -0.5 * (2 * math.log(2.0 * math.pi) + diag.log().sum(dim=1))
        p = float(10.0 ** torch.empty(1).uniform_(-4.0, math.log10(1.0 / 3.0), generator=g)); prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64)
        z, h = torch.empty(1, 2).uniform_(-2.0, 2.0, generator=g).to(torch.float64), torch.tensor([float(10.0 ** torch.empty(1).uniform_(-3.0, -1.0, generator=g))], dtype=torch.float64)
        r = math.sqrt(0.5) * float(h[0])
        if any(abs(float(lck[k] - lck[j]) - 0.5 * float((z[0].square() * (inv_d[k] - inv_d[j])).sum())) < 1.5 * (2.0 * r * float((z[0] * (inv_d[k] - inv_d[j])).norm()) + r * r * float((inv_d[k] - inv_d[j]).abs().max())) for k in range(3) for j in range(k + 1, 3)): continue
        Dq, Mq, sc, _ = _gl_moments(z, h, inv_d, lck, prior, _GL8[2]); D16, M16, _, _ = _gl_moments(z, h, inv_d, lck, prior, _GL16_2)
        e2s, L, U, c = math.exp(2.0 * float(sc[0])), z[0] - 0.5 * h[0], z[0] + 0.5 * h[0], lck.exp()
        q = inv_d[:, None, :] + inv_d[None, :, :]; sq = (q * 0.5).sqrt()
        J0 = (math.pi / (2.0 * q)).sqrt() * (torch.erf(U[None, None, :] * sq) - torch.erf(L[None, None, :] * sq))
        J1 = (torch.exp(-0.5 * q * L[None, None, :].square()) - torch.exp(-0.5 * q * U[None, None, :].square())) / q
        Bab = c[:, None] * c[None, :] * J0[:, :, 0] * J0[:, :, 1]
        Xab = torch.stack([c[:, None] * c[None, :] * (J1[:, :, 0] - z[0, 0] * J0[:, :, 0]) * J0[:, :, 1], c[:, None] * c[None, :] * (J1[:, :, 1] - z[0, 1] * J0[:, :, 1]) * J0[:, :, 0]], dim=-1)
        t = torch.eye(3, dtype=torch.float64) - prior[None, :]; Dc, Mc = torch.einsum("ka,kb,ab->k", t, t, Bab), torch.einsum("ka,kb,abd->kd", t, t, Xab)
        Dqc, Mqc = Dq[0] * e2s, Mq[0] * e2s; max_rel = max(max_rel, float(((Dqc - Dc).abs() / Dc.abs().clamp_min(1e-30)).max()), float(((Mqc - Mc).abs() / Mc.abs().clamp_min(1e-30)).max()))
        max_norm = max(max_norm, float(((Dqc - Dc).abs() / torch.maximum(Dc.abs(), Dqc.abs()).clamp_min(1e-30)).max()), float(((Mqc - Mc).abs().amax(dim=-1) / torch.maximum(Mc.abs().amax(dim=-1), Mqc.abs().amax(dim=-1)).clamp_min(1e-30)).max()))
        max_gl = max(max_gl, float(((Dq - D16).abs() / D16.abs().clamp_min(1e-30)).max()), float(((Mq - M16).abs() / M16.abs().clamp_min(1e-30)).max())); n_ok += 1
    ok_cnt, min_slack, pts, wts = 0, float("inf"), _GL16_2[0], _GL16_2[1]
    for idx in range(200):
        diag = torch.exp(torch.empty(3, 2).uniform_(-2.0, 2.0, generator=g)).to(torch.float64); inv_d = 1.0 / diag
        lck = -0.5 * (2 * math.log(2.0 * math.pi) + diag.log().sum(dim=1))
        p = float([1.0 / 3.0, 1e-2, 1e-4][idx % 3]); prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64)
        h = torch.tensor([float(10.0 ** torch.empty(1).uniform_(-3.0, math.log10(0.3), generator=g))], dtype=torch.float64); z = None
        if idx < 100:
            B, c0 = inv_d[0] - inv_d[1], float(lck[0] - lck[1])
            for _ in range(50):
                th = float(torch.empty(1).uniform_(0.0, 2.0 * math.pi, generator=g)); u = torch.tensor([math.cos(th), math.sin(th)], dtype=torch.float64); uBu = float((u.square() * B).sum())
                if uBu != 0 and 2.0 * c0 / uBu >= 0: z = (u * math.sqrt(2.0 * c0 / uBu))[None, :]; break
        if z is None: z = torch.empty(1, 2).uniform_(-1.5, 1.5, generator=g).to(torch.float64)
        ok, lo, hi = _s330_interval(z, h, diag, prior, _GL8[2]); y = z[:, None, :] + 0.5 * h[:, None, None] * pts[None, :, :]
        lf = lck[None, None, :] - 0.5 * torch.einsum("bqd,kd->bqk", y.square(), inv_d)
        ref = float((wts[None, :] * (0.5 * h[:, None]).pow(2) * (prior[None, None, :] * lf.exp() * (lf - torch.logsumexp(prior.log()[None, None, :] + lf, dim=2, keepdim=True))).sum(dim=2)).sum())
        lv, hv = float(lo[0]), float(hi[0])
        if bool(ok[0]) and lv <= ref <= hv: ok_cnt += 1; min_slack = min(min_slack, min(ref - lv, hv - ref) / max(hv - lv, 1e-300))
    return {"n_cells": n_ok, "max_norm_diff_closed_form": max_norm, "max_rel_diff_closed_form": max_rel, "max_rel_diff_gl16": max_gl}, {"n_cubes": 200, "contained": ok_cnt, "min_slack_frac": min_slack}
def main() -> None:
    global _EMPTY, _USE_330
    _EMPTY, _USE_330, prev, enc_all = 0, True, json.loads(PREV_329.read_text(encoding="utf-8")), []
    prev_map = {(x["family"], x["T"], x["d"], x["p"], x["N"]): x["rho_cert"] for x in prev["rows"]}
    t0_w, t0_c = time.perf_counter(), time.process_time(); mom_chk, p5_chk = _checks()
    def _wrap(diag, prior, H, pair_lo, budget):
        r = _enclose_track(diag, prior, H, pair_lo, budget)
        enc_all.append({"D": int(diag.shape[1]), "p": float(1.0 - prior[0].item()) * 0.5, "cells": r[2], "applied_329": r[4], "tightest_330": r[5], "rel_width": r[3], "hit_budget": r[2] >= budget})
        return r[:4]
    s326.OUT_DIR, s326.D2_BUDGET, s326._eval_cells, s326._enclose = OUT_DIR, D2_BUDGET, _eval_cells_330, _wrap
    s326.main(); res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8")); rows = res["rows"]
    for x in rows: x["rho_2324"] = prev_map[(x["family"], x["T"], x["d"], x["p"], x["N"])]
    d2_pm, d2_m = prev["d2_nL_median_rel_width"], statistics.median(x["rel_width"] for x in res["enc_widths"] if x["D"] == 2)
    d2_ph, d2_h = sum(1 for x in prev["enc_widths_all"] if x["D"] == 2 and x["hit_budget"]), sum(1 for x in enc_all if x["D"] == 2 and x["hit_budget"])
    d2_tot, d2_ti = sum(x["cells"] for x in enc_all if x["D"] == 2), sum(x["tightest_330"] for x in enc_all if x["D"] == 2)
    q4, marks, pq4 = {}, (1024, 4096, 16384, 65536), torch.tensor([1.0 - 2e-4, 1e-4, 1e-4], dtype=torch.float64)
    wp, Hq = (2.0 * pq4[:, None] * pq4[None, :] / (pq4[:, None] + pq4[None, :])).fill_diagonal_(0.0), float(-(pq4 * pq4.log()).sum())
    for lb, dl in [("i", [[1., 1.], [4., 4.], [1., 1.]]), ("ii", [[1., 1.], [4., 1.], [1., 1.]])]:
        diag = torch.tensor(dl, dtype=torch.float64); _, cb = s326._pairwise_divergences([[torch.diag(d)] for d in diag], 0.5)
        pl, q4[lb] = float((wp * (1.0 - torch.exp(-cb[:, :, 0])).square()).max()), {}
        for rn, fl in [("s329", False), ("s330", True)]:
            _USE_330 = fl; il, ih, nc, rw, na, nt, mr, f1 = _enclose_track(diag, pq4, Hq, pl, 1 << 16, marks=marks)
            q4[lb][rn] = {"I_lo": il, "I_hi": ih, "cells": nc, "applied_329": na, "tightest_330": nt, "rel_width": rw, "at_marks": {str(k): v for k, v in mr.items()}, "first_le_1e2": f1}
    _USE_330, ref_i = True, 1.5342055181e-4
    preds = {"P1": d2_h <= 0.5 * d2_ph, "P2": d2_m <= 0.5 * d2_pm, "P3": all(x["rho_cert"] <= x["r_hat"] + 3.0 * x["se_r"] for x in rows) and all(x["rho_cert"] >= x["rho_2324"] - 1e-12 for x in rows) and _EMPTY == 0,
             "P4": q4["ii"]["s330"]["first_le_1e2"] is not None and q4["ii"]["s330"]["first_le_1e2"] <= 4096, "P5": p5_chk["contained"] == 200}
    out = {"issue": 2334, "git_sha": s326.gmod._git_sha(REPO_ROOT), "d2_budget": D2_BUDGET, "cmd": " ".join(sys.argv), "env": {"cpu_model": _cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1},
           "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c, "empty_intersections": _EMPTY, "predictions": preds, "moment_check": mom_chk, "p5_check": p5_chk,
           "d2_prev_budget_hits": d2_ph, "d2_budget_hits": d2_h, "d2_prev_median_rel_width": d2_pm, "d2_nL_median_rel_width": d2_m, "d2_tightest_330_cells": d2_ti, "d2_total_final_cells": d2_tot,
           "d2_tightest_330_frac": d2_ti / d2_tot if d2_tot else 0.0, "q4_prime": q4, "q4_i_ref_mpmath": ref_i, "q4_i_contains_ref": {k: v["I_lo"] <= ref_i <= v["I_hi"] for k, v in q4["i"].items()},
           "lo_active": res["lo_active"], "hi_active": res["hi_active"], "sanity_violations": res["sanity_violations"], "enc_widths_nL": res["enc_widths"], "enc_widths_all": enc_all, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDS:", preds, f"hits={d2_h}/{d2_ph} d2_med={d2_m:.6g} tight={d2_ti}/{d2_tot} mom_norm={mom_chk['max_norm_diff_closed_form']:.2e} mom_cf={mom_chk['max_rel_diff_closed_form']:.2e} mom_gl16={mom_chk['max_rel_diff_gl16']:.2e} p5={p5_chk['contained']}/200 wall={out['total_wall_s']:.1f}s cpu={out['total_cpu_s']:.1f}s")

if __name__ == "__main__": main()
