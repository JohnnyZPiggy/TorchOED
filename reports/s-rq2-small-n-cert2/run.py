"""Gate §326 ∩ §328 certified small-N regret ratio on the 600 frozen K=3 cells (#2317)."""
from __future__ import annotations
import importlib.util, json, math, os, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]

_sp = importlib.util.spec_from_file_location("s326_run", REPO_ROOT / "reports/s-rq2-small-n-cert/run.py")
s326 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(s326)
from torchoed.causal import _pairwise_divergences, graph_information_bounds

OUT_DIR = Path(__file__).resolve().parent
PREV_RESULTS = REPO_ROOT / "reports/s-rq2-small-n-cert/results.json"
D2_BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else (1 << 18)
_NS = torch.arange(33, dtype=torch.float64)
_DEN = (_NS + 1.0) * (_NS + 2.0)


def _cpu_model() -> str:
    if sys.platform == "win32":
        o = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True, capture_output=True)
        if o.returncode == 0 and o.stdout.strip():
            return o.stdout.strip().splitlines()[0].strip()
    elif Path("/proc/cpuinfo").exists():
        for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.lower().startswith("model name"):
                return ln.split(":", 1)[1].strip()
    return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")


def _j_bounds(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = t - 1.0
    ax = x.abs()
    near = ax < 0.5
    s = torch.zeros_like(t)
    rem = torch.zeros_like(t)
    if bool(near.any()):
        xn = x[near]
        p = (-xn[:, None]).pow(_NS[None, :])
        s[near] = (p / _DEN[None, :]).sum(dim=1)
        axn = ax[near]
        rem[near] = axn.pow(33) / (34.0 * 35.0 * (1.0 - axn))
    ts = t.clamp_min(1e-300)
    phi = torch.where(t > 0, ts * ts.log() - t + 1.0, torch.ones_like(t))
    far = torch.where(t == 0, torch.ones_like(t), phi / x.square().clamp_min(1e-300))
    j_lo = torch.where(near, (s - rem).clamp_min(0.0), far)
    j_hi = torch.where(near, s + rem, far)
    return j_lo.clamp(0.0, 1.0), j_hi.clamp(0.0, 1.0)


def _eval_cells_328(z: torch.Tensor, h: torch.Tensor, diag: torch.Tensor, prior: torch.Tensor,
                    log_inv_pi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    K, D = int(diag.shape[0]), int(diag.shape[1])
    a = float(diag.min().item())
    inv_d = 1.0 / diag
    log_pi = -log_inv_pi
    log_ck = -0.5 * (D * math.log(2.0 * math.pi) + diag.log().sum(dim=1))
    r = (math.sqrt(D) * 0.5) * h
    z_inv = z[:, None, :] * inv_d[None, :, :]
    v = (z_inv * z[:, None, :]).sum(dim=2)
    e = 2.0 * r[:, None] * z_inv.square().sum(dim=2).sqrt() + (r[:, None].square() / a)
    log_lk = log_ck[None, :] - 0.5 * (v + e)
    log_uk = log_ck[None, :] - 0.5 * (v - e).clamp_min(0.0)
    log_ml = torch.logsumexp(log_pi[None, :] + log_lk, dim=1, keepdim=True)
    log_mu = torch.logsumexp(log_pi[None, :] + log_uk, dim=1, keepdim=True)
    lk, uk = log_lk.exp(), log_uk.exp()
    ml, mu = log_ml.exp(), log_mu.exp()
    pl, pu = prior[None, :] * lk, prior[None, :] * uk
    cap = (pu * log_inv_pi[None, :]).sum(dim=1)
    # §326 (c)
    gl, gu = log_lk - log_mu, log_uk - log_ml
    p1, p2, p3, p4 = pl * gl, pl * gu, pu * gl, pu * gu
    lo_326 = torch.minimum(torch.minimum(p1, p2), torch.minimum(p3, p4)).sum(dim=1).clamp_min(0.0)
    hi_326 = torch.minimum(torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4)).sum(dim=1), cap).clamp_min(0.0)
    lo_326 = torch.where(torch.isfinite(lo_326) & (lk > 0).all(dim=1), lo_326, torch.zeros_like(lo_326))
    hi_326 = torch.where(torch.isfinite(hi_326), hi_326, cap)
    # §328 (b) second-order midpoint enclosure
    norm_Ak = inv_d.amax(dim=1)
    Vk = z_inv.square().sum(dim=2).sqrt() + r[:, None] * norm_Ak[None, :]
    Ek = torch.maximum((log_lk - log_mu).abs(), (log_uk - log_ml).abs())
    M_hess = (pu * Ek * (Vk.square() + norm_Ak[None, :])).sum(dim=1)
    for k in range(K):
        for j in range(k + 1, K):
            B_kj = inv_d[k] - inv_d[j]
            Bz = z * B_kj[None, :]
            W_kj = Bz.square().sum(dim=1).sqrt() + r * B_kj.abs().max()
            M_hess = M_hess + torch.exp(log_pi[k] + log_uk[:, k] + log_pi[j] + log_uk[:, j] - log_ml[:, 0]) * W_kj.square()
    log_fz = log_ck[None, :] - 0.5 * v
    log_mz = torch.logsumexp(log_pi[None, :] + log_fz, dim=1, keepdim=True)
    gz = (prior[None, :] * log_fz.exp() * (log_fz - log_mz)).sum(dim=1)
    rad = M_hess * (D / 24.0) * h.square()
    lo_b, hi_b = (gz - rad).clamp_min(0.0), torch.minimum(gz + rad, cap).clamp_min(0.0)
    # §328 (c) relative cell enclosure via pairwise expm1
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
            ex_lo = torch.expm1(dlogc - 0.5 * (zBz + err))
            ex_hi = torch.expm1(dlogc - 0.5 * (zBz - err))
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
    # §328 (d) intersection with fallback to §326 when (b) or (c) is non-finite
    lo, hi = lo_326, hi_326
    ok_b = torch.isfinite(lo_b) & torch.isfinite(hi_b) & (hi_b >= lo_b)
    lo, hi = torch.where(ok_b, torch.maximum(lo, lo_b), lo), torch.where(ok_b, torch.minimum(hi, hi_b), hi)
    ok_c = torch.isfinite(lo_c) & torch.isfinite(hi_c) & (hi_c >= lo_c)
    lo, hi = torch.where(ok_c, torch.maximum(lo, lo_c), lo), torch.where(ok_c, torch.minimum(hi, hi_c), hi)
    vol = h.pow(D)
    lo_v = lo.clamp_min(0.0)
    hi_v = torch.maximum(hi, lo_v).clamp_min(0.0)
    return vol * lo_v * (1.0 - 1e-12), vol * hi_v * (1.0 + 1e-12)


def main() -> None:
    torch.set_num_threads(1)
    s326._eval_cells = _eval_cells_328
    t0_w, t0_c = time.perf_counter(), time.process_time()
    prev = json.loads(PREV_RESULTS.read_text(encoding="utf-8"))
    prev_map = {(x["family"], x["T"], x["d"], x["p"], x["N"]): x["rho_cert"] for x in prev["rows"]}
    src = json.loads(s326.SRC_RESULTS.read_text(encoding="utf-8"))["cells"]
    rows, enc_all, enc_nL, sanity_viol, enc_cache, fam_cache = [], [], [], [], {}, {}
    lo_act, hi_act = {"L_pi": 0, "pair_b": 0, "enclosure": 0}, {"global_upper": 0, "H": 0, "F": 0, "U_ref": 0, "enclosure": 0}
    for i, r in enumerate(src):
        fam, T, d, p, N = int(r["family"]), int(r["T"]), int(r["d"]), float(r["p"]), int(r["N"])
        n_L_t = tuple(int(x) for x in r["n_L"])
        prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64)
        log_pi = prior.log()
        H = float(-(prior * log_pi).sum().item())
        key = (fam, T, d)
        if key not in fam_cache:
            covs, lam = s326.gmod._build_family_covs(*key)
            kl_t, c_b_t = _pairwise_divergences(covs, 0.5)
            fam_cache[key] = (covs, lam, kl_t, c_b_t)
        covs, lam, kl_t, c_b_t = fam_cache[key]
        b_res = graph_information_bounds(covs, prior, torch.tensor(n_L_t, dtype=torch.float64))
        g_up, g_rat, L_pi = float(b_res["global_upper"].item()), float(b_res["global_ratio"].item()), float(b_res["lower"].item())
        D_dim = d * N
        w_pair = 2.0 * prior[:, None] * prior[None, :] / (prior[:, None] + prior[None, :])
        w_pair.fill_diagonal_(0.0)
        best_hi, best_hi_src, nL_pair_lo, nL_enc_lo = -1.0, "H", 0.0, 0.0
        for alloc in s326._allocs(T, N):
            nt = torch.tensor(alloc, dtype=torch.float64)
            kl, cb = torch.einsum("klt,t->kl", kl_t, nt), torch.einsum("klt,t->kl", c_b_t, nt)
            F_n = float(-(prior * torch.logsumexp(log_pi[None, :] - kl, dim=1)).sum().item())
            U_ref = float((prior[:, None] * kl).sum(dim=0).min().item())
            p_lo = float((w_pair * (1.0 - torch.exp(-cb)).square()).max().item())
            cands = {"H": H, "F": F_n, "U_ref": U_ref}
            if D_dim <= 2:
                ekey = (fam, T, d, p, alloc, D2_BUDGET)
                if ekey not in enc_cache:
                    res_e = s326._enclose(s326._diag_for_alloc(lam, alloc), prior, H, p_lo, (1 << 16) if D_dim == 1 else D2_BUDGET)
                    enc_cache[ekey] = res_e
                    enc_all.append({"D": D_dim, "p": p, "cells": res_e[2], "rel_width": res_e[3], "family": fam, "T": T, "d": d, "N": N, "alloc": list(alloc)})
                ilo, ihi, ncells, rw = enc_cache[ekey]
                cands["enclosure"] = ihi
                if alloc == n_L_t:
                    nL_enc_lo = ilo
                    enc_nL.append({"D": D_dim, "p": p, "cells": ncells, "rel_width": rw, "family": fam, "T": T, "d": d, "N": N})
                    if ilo > float(r["i_L"]) + 3.0 * float(r["se_L"]):
                        sanity_viol.append({"family": fam, "T": T, "d": d, "N": N, "p": p, "ilo": ilo, "i_L": r["i_L"], "se_L": r["se_L"]})
            if alloc == n_L_t:
                nL_pair_lo = p_lo
            src_hi = min(cands, key=cands.get)
            if cands[src_hi] > best_hi:
                best_hi, best_hi_src = cands[src_hi], src_hi
        lo_cands = {"L_pi": L_pi, "pair_b": nL_pair_lo} | ({"enclosure": nL_enc_lo} if D_dim <= 2 else {})
        src_lo = max(lo_cands, key=lo_cands.get)
        lo_act[src_lo] += 1
        hi_final_src = "global_upper" if g_up < best_hi else best_hi_src
        hi_act[hi_final_src] += 1
        u_final = min(g_up, best_hi)
        rho_cert = lo_cands[src_lo] / u_final if u_final > 0.0 else 1.0
        r_hat, se_r = float(r["r_hat"]), float(r["se_r"])
        rho_2312 = prev_map[(fam, T, d, p, N)]
        rows.append({"family": fam, "T": T, "d": d, "p": p, "N": N, "D": D_dim, "n_L": list(n_L_t),
                     "r_hat": r_hat, "se_r": se_r, "global_ratio": g_rat, "rho_2312": rho_2312,
                     "rho_cert": rho_cert, "rho_over_r": rho_cert / r_hat if r_hat > 0.0 else 1.0,
                     "lo_src": src_lo, "hi_src": hi_final_src})
        if (i + 1) % 100 == 0:
            print(f"[{i+1}/600] wall={time.perf_counter()-t0_w:.1f}s cpu={time.process_time()-t0_c:.1f}s encs={len(enc_cache)}", flush=True)
    d2_med = float(torch.tensor([x["rel_width"] for x in enc_nL if x["D"] == 2], dtype=torch.float64).median())
    w22 = next(x for x in rows if x["family"] == 22 and x["T"] == 3 and x["d"] == 1 and x["N"] == 1 and abs(x["p"] - 1e-4) < 1e-12)
    p1e4_med = float(torch.tensor([x["rho_over_r"] for x in rows if abs(x["p"] - 1e-4) < 1e-12], dtype=torch.float64).median())
    preds = {"P1": d2_med <= 0.3, "P2": w22["rho_cert"] >= 0.9, "P3": p1e4_med >= 0.5,
             "P4": all(x["rho_cert"] <= x["r_hat"] + 3.0 * x["se_r"] for x in rows),
             "P5": all(x["rho_cert"] >= x["rho_2312"] - 1e-12 for x in rows)}
    out = {"issue": 2317, "git_sha": s326.gmod._git_sha(REPO_ROOT), "d2_budget": D2_BUDGET,
           "cmd": " ".join(sys.argv), "env": {"cpu_model": _cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1},
           "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
           "predictions": preds, "d2_nL_median_rel_width": d2_med, "p1e4_median_rho_over_r": p1e4_med,
           "worst_2151_cell": w22, "lo_active": lo_act, "hi_active": hi_act,
           "sanity_violations": sanity_viol, "enc_widths_nL": enc_nL, "enc_widths_all": enc_all, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDS:", preds, f"d2_med={d2_med:.4f} p1e4_med={p1e4_med:.4f} w22={w22['rho_cert']:.6f} wall={out['total_wall_s']:.1f}s cpu={out['total_cpu_s']:.1f}s sanity_viol={len(sanity_viol)}")


if __name__ == "__main__":
    main()
