"""Gate §326 ∩ §328 certified small-N regret ratio on the 600 frozen K=3 cells (#2317)."""
from __future__ import annotations
import importlib.util, json, math, platform, statistics, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]

_sp = importlib.util.spec_from_file_location("s326_run", REPO_ROOT / "reports/s-rq2-small-n-cert/run.py")
s326 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(s326)

OUT_DIR = Path(__file__).resolve().parent
PREV_RESULTS = REPO_ROOT / "reports/s-rq2-small-n-cert/results.json"
D2_BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else (1 << 18)
_NS = torch.arange(33, dtype=torch.float64)
_DEN = (_NS + 1.0) * (_NS + 2.0)
_EMPTY_INTERSECTIONS = 0


def _cpu_model() -> str:
    p = Path("/proc/cpuinfo")
    return next((l.split(":", 1)[1].strip() for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.lower().startswith("model name")), "") if p.exists() else (platform.processor() or "unknown")


def _j_bounds(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = t - 1.0
    ax = x.abs()
    near = ax < 0.5
    s, rem = torch.zeros_like(t), torch.zeros_like(t)
    if bool(near.any()):
        xn, axn = x[near], ax[near]
        s[near] = ((-xn[:, None]).pow(_NS[None, :]) / _DEN[None, :]).sum(dim=1)
        rem[near] = axn.pow(33) / (34.0 * 35.0 * (1.0 - axn))
    ts = t.clamp_min(1e-300)
    phi = torch.where(t > 0, ts * ts.log() - t + 1.0, torch.ones_like(t))
    far = torch.where(t == 0, torch.ones_like(t), phi / x.square().clamp_min(1e-300))
    return torch.where(near, (s - rem).clamp_min(0.0), far).clamp(0.0, 1.0), torch.where(near, s + rem, far).clamp(0.0, 1.0)


def _eval_cells_328(z: torch.Tensor, h: torch.Tensor, diag: torch.Tensor, prior: torch.Tensor,
                    log_inv_pi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _EMPTY_INTERSECTIONS
    K, D = int(diag.shape[0]), int(diag.shape[1])
    a, inv_d, log_pi = float(diag.min().item()), 1.0 / diag, -log_inv_pi
    log_ck = -0.5 * (D * math.log(2.0 * math.pi) + diag.log().sum(dim=1))
    r = (math.sqrt(D) * 0.5) * h
    z_inv = z[:, None, :] * inv_d[None, :, :]
    v = (z_inv * z[:, None, :]).sum(dim=2)
    e = 2.0 * r[:, None] * z_inv.square().sum(dim=2).sqrt() + (r[:, None].square() / a)
    log_lk, log_uk = log_ck[None, :] - 0.5 * (v + e), log_ck[None, :] - 0.5 * (v - e).clamp_min(0.0)
    log_ml = torch.logsumexp(log_pi[None, :] + log_lk, dim=1, keepdim=True)
    log_mu = torch.logsumexp(log_pi[None, :] + log_uk, dim=1, keepdim=True)
    lk, uk, ml, mu = log_lk.exp(), log_uk.exp(), log_ml.exp(), log_mu.exp()
    pl, pu = prior[None, :] * lk, prior[None, :] * uk
    cap = (pu * log_inv_pi[None, :]).sum(dim=1)
    gl, gu = log_lk - log_mu, log_uk - log_ml
    p1, p2, p3, p4 = pl * gl, pl * gu, pu * gl, pu * gu
    lo_326 = torch.minimum(torch.minimum(p1, p2), torch.minimum(p3, p4)).sum(dim=1).clamp_min(0.0)
    hi_326 = torch.minimum(torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4)).sum(dim=1), cap).clamp_min(0.0)
    lo_326 = torch.where(torch.isfinite(lo_326) & (lk > 0).all(dim=1), lo_326, torch.zeros_like(lo_326))
    hi_326 = torch.where(torch.isfinite(hi_326), hi_326, cap)
    norm_Ak = inv_d.amax(dim=1)
    Vk = z_inv.square().sum(dim=2).sqrt() + r[:, None] * norm_Ak[None, :]
    Ek = torch.maximum((log_lk - log_mu).abs(), (log_uk - log_ml).abs())
    M_hess = (pu * Ek * (Vk.square() + norm_Ak[None, :])).sum(dim=1)
    for k in range(K):
        for j in range(k + 1, K):
            B_kj = inv_d[k] - inv_d[j]
            W_kj = (z * B_kj[None, :]).square().sum(dim=1).sqrt() + r * B_kj.abs().max()
            M_hess = M_hess + torch.exp(log_pi[k] + log_uk[:, k] + log_pi[j] + log_uk[:, j] - log_ml[:, 0]) * W_kj.square()
    log_fz = log_ck[None, :] - 0.5 * v
    log_mz = torch.logsumexp(log_pi[None, :] + log_fz, dim=1, keepdim=True)
    gz = (prior[None, :] * log_fz.exp() * (log_fz - log_mz)).sum(dim=1)
    rad = M_hess * (D / 24.0) * h.square()
    lo_b, hi_b = (gz - rad).clamp_min(0.0), torch.minimum(gz + rad, cap).clamp_min(0.0)
    d_lo, d_hi = torch.zeros_like(lk), torch.zeros_like(lk)
    for k in range(K):
        for j in range(K):
            if k == j:
                continue
            B_kj = inv_d[k] - inv_d[j]
            Bz = z * B_kj[None, :]
            zBz = (Bz * z).sum(dim=1)
            err = 2.0 * r * Bz.square().sum(dim=1).sqrt() + r.square() * B_kj.abs().max()
            dlogc = log_ck[k] - log_ck[j]
            ex_lo, ex_hi = torch.expm1(dlogc - 0.5 * (zBz + err)), torch.expm1(dlogc - 0.5 * (zBz - err))
            lj, uj = lk[:, j], uk[:, j]
            q1, q2, q3, q4 = lj * ex_lo, lj * ex_hi, uj * ex_lo, uj * ex_hi
            d_lo[:, k] = d_lo[:, k] + prior[j] * torch.minimum(torch.minimum(q1, q2), torch.minimum(q3, q4))
            d_hi[:, k] = d_hi[:, k] + prior[j] * torch.maximum(torch.maximum(q1, q2), torch.maximum(q3, q4))
    D_lo = torch.where((d_lo <= 0) & (d_hi >= 0), torch.zeros_like(d_lo), torch.minimum(d_lo.abs(), d_hi.abs()))
    D_hi = torch.maximum(d_lo.abs(), d_hi.abs())
    J_u_lo, _ = _j_bounds((log_uk - log_ml).exp())
    _, J_l_hi = _j_bounds((log_lk - log_mu).exp())
    lo_c = (prior[None, :] * D_lo.square() * J_u_lo / mu).sum(dim=1)
    hi_c = (prior[None, :] * D_hi.square() * J_l_hi / ml).sum(dim=1)
    lo, hi = lo_326, hi_326
    ok_b = torch.isfinite(lo_b) & torch.isfinite(hi_b) & (hi_b >= lo_b)
    lo, hi = torch.where(ok_b, torch.maximum(lo, lo_b), lo), torch.where(ok_b, torch.minimum(hi, hi_b), hi)
    ok_c = torch.isfinite(lo_c) & torch.isfinite(hi_c) & (hi_c >= lo_c)
    lo, hi = torch.where(ok_c, torch.maximum(lo, lo_c), lo), torch.where(ok_c, torch.minimum(hi, hi_c), hi)
    vol, lo_v = h.pow(D), lo.clamp_min(0.0)
    _EMPTY_INTERSECTIONS += int((hi < lo_v).sum().item())
    hi_v = torch.maximum(hi, lo_v).clamp_min(0.0)
    return vol * lo_v * (1.0 - 1e-12), vol * hi_v * (1.0 + 1e-12)


def main() -> None:
    global _EMPTY_INTERSECTIONS
    _EMPTY_INTERSECTIONS = 0
    prev = json.loads(PREV_RESULTS.read_text(encoding="utf-8"))
    prev_map = {(x["family"], x["T"], x["d"], x["p"], x["N"]): x["rho_cert"] for x in prev["rows"]}
    orig_enclose = s326._enclose
    enc_all: list[dict] = []

    def _track_enclose(diag, prior, H, pair_lo, budget):
        res_e = orig_enclose(diag, prior, H, pair_lo, budget)
        enc_all.append({"D": int(diag.shape[1]), "p": float(1.0 - prior[0].item()) * 0.5,
                        "cells": res_e[2], "rel_width": res_e[3], "hit_budget": res_e[2] >= budget})
        return res_e

    s326.OUT_DIR, s326.D2_BUDGET = OUT_DIR, D2_BUDGET
    s326._eval_cells, s326._enclose = _eval_cells_328, _track_enclose
    t0_w, t0_c = time.perf_counter(), time.process_time()
    s326.main()
    res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    rows = res["rows"]
    for x in rows:
        x["rho_2312"] = prev_map[(x["family"], x["T"], x["d"], x["p"], x["N"])]
    enc_nL = res["enc_widths"]
    d2_med = statistics.median(x["rel_width"] for x in enc_nL if x["D"] == 2)
    w22 = next(x for x in rows if x["family"] == 22 and x["T"] == 3 and x["d"] == 1 and x["N"] == 1 and abs(x["p"] - 1e-4) < 1e-12)
    p1e4_med = statistics.median(x["rho_over_r"] for x in rows if abs(x["p"] - 1e-4) < 1e-12)
    preds = {"P1": d2_med <= 0.3, "P2": w22["rho_cert"] >= 0.9, "P3": p1e4_med >= 0.5,
             "P4": all(x["rho_cert"] <= x["r_hat"] + 3.0 * x["se_r"] for x in rows),
             "P5": all(x["rho_cert"] >= x["rho_2312"] - 1e-12 for x in rows)}
    out = {"issue": 2317, "git_sha": s326.gmod._git_sha(REPO_ROOT), "d2_budget": D2_BUDGET,
           "cmd": " ".join(sys.argv), "env": {"cpu_model": _cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1},
           "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
           "empty_intersections": _EMPTY_INTERSECTIONS, "predictions": preds,
           "d2_nL_median_rel_width": d2_med, "p1e4_median_rho_over_r": p1e4_med,
           "worst_2151_cell": w22, "lo_active": res["lo_active"], "hi_active": res["hi_active"],
           "sanity_violations": res["sanity_violations"], "enc_widths_nL": enc_nL, "enc_widths_all": enc_all, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    d2_hits = sum(1 for x in enc_all if x["D"] == 2 and x["hit_budget"])
    print("PREDS:", preds, f"empty={_EMPTY_INTERSECTIONS} d2_hits={d2_hits} d2_med={d2_med:.6f} p1e4_med={p1e4_med:.6f} w22={w22['rho_cert']:.6f} wall={out['total_wall_s']:.1f}s cpu={out['total_cpu_s']:.1f}s sanity_viol={len(res['sanity_violations'])}")


if __name__ == "__main__":
    main()
