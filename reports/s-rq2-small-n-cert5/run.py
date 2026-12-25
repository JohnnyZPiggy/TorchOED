"""Gate §331 Gamma-reduced enclosures for the 300 frozen K=3 D∈{4,8} cells (#2341)."""
from __future__ import annotations
import importlib.util, json, math, platform, random, statistics, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]
_sp = importlib.util.spec_from_file_location("s326_run", REPO_ROOT / "reports/s-rq2-small-n-cert/run.py")
s326 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(s326)
OUT_DIR = Path(__file__).resolve().parent
BASE_PATH = REPO_ROOT / ("reports/s-rq2-small-n-cert4/results.json" if (REPO_ROOT / "reports/s-rq2-small-n-cert4/results.json").exists() else "reports/s-rq2-small-n-cert3/results.json")
PREV_2336 = REPO_ROOT / "reports/s-rq2-small-n-cert3/results.json"
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else (1 << 18)
_EMPTY = 0

def _cpu_model() -> str:
    p = Path("/proc/cpuinfo")
    return next((l.split(":", 1)[1].strip() for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.startswith("model name")), platform.processor()) if p.exists() else platform.processor()

def _reduce_gamma(lam: torch.Tensor, alloc: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """§331 (a): build merged (a, theta) with shapes (R,) and (K, R)."""
    K, groups = lam.shape[0], []
    for t, n_t in enumerate(alloc):
        if n_t <= 0: continue
        for i in range(lam.shape[2]):
            col = lam[:, t, i]
            r = [float(col[k] / col[0]) for k in range(K)]
            if max(abs(rk - 1.0) for rk in r) <= 1e-12: continue
            for g in groups:
                if max(abs(r[k] - g[0][k]) / max(r[k], g[0][k], 1e-30) for k in range(K)) <= 1e-12:
                    g[1] += 0.5 * n_t; break
            else:
                groups.append([r, 0.5 * n_t])
    if not groups:
        return torch.empty(0, dtype=torch.float64), torch.empty(K, 0, dtype=torch.float64)
    return torch.tensor([g[1] for g in groups], dtype=torch.float64), torch.tensor([[g[0][k] for g in groups] for k in range(K)], dtype=torch.float64)

def _upper_gamma_z(a: float, log_eps: float) -> float:
    lo, hi = a, max(2.0 * a, a - 2.0 * log_eps + 10.0)
    while a - hi + a * math.log(hi / a) > log_eps: hi *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if a - mid + a * math.log(mid / a) <= log_eps: hi = mid
        else: lo = mid
    return hi

def _init_box(a: torch.Tensor, theta: torch.Tensor, prior: torch.Tensor, H: float, pair_lo: float):
    R = int(a.shape[0])
    log_eps = math.log(min(0.5, max(1e-6 * pair_lo, 1e-30) / (2.0 * R * max(H, 1e-30))))
    log_th = theta.log()
    ap = torch.tensor([float(log_th[:, j].min()) + (log_eps + math.lgamma(float(a[j]) + 1.0)) / float(a[j]) for j in range(R)], dtype=torch.float64)
    bp = torch.tensor([float(log_th[:, j].max()) + math.log(_upper_gamma_z(float(a[j]), log_eps)) for j in range(R)], dtype=torch.float64)
    x, z = ap.exp()[None, :] / theta, bp.exp()[None, :] / theta
    L = torch.exp((a[None, :] * x.clamp_min(1e-300).log() - torch.lgamma(a + 1.0)[None, :]).clamp_max(0.0))
    U = torch.where(z <= a[None, :], torch.ones_like(z), torch.exp((a[None, :] - z + a[None, :] * (z / a[None, :]).clamp_min(1e-300).log()).clamp_max(0.0)))
    return ap, bp, float((prior * (-prior.log()) * (L + U).sum(dim=1).clamp_max(1.0)).sum().item())

def _eval_boxes(ap, bp, a, theta, inv_th, log_th, lgamma_a, prior, log_pi, log_inv_pi, c_lk, m_lkj):
    global _EMPTY
    alpha, beta = ap.exp(), bp.exp()
    m_pos = m_lkj >= 0.0
    d_lo = c_lk[None] + torch.where(m_pos[None], m_lkj[None] * alpha[:, None, None, :], m_lkj[None] * beta[:, None, None, :]).sum(dim=3)
    d_hi = c_lk[None] + torch.where(m_pos[None], m_lkj[None] * beta[:, None, None, :], m_lkj[None] * alpha[:, None, None, :]).sum(dim=3)
    B_lo = -torch.logsumexp(log_pi[None, :, None] + d_hi, dim=1)
    B_hi = -torch.logsumexp(log_pi[None, :, None] + d_lo, dim=1)
    xa, xb = alpha[:, None, :] * inv_th[None], beta[:, None, :] * inv_th[None]
    pPk = prior[None, :] * (torch.special.gammainc(a[None, None], xb) - torch.special.gammainc(a[None, None], xa)).clamp_min(0.0).prod(dim=2)
    lo_b = (pPk * B_lo).sum(dim=1).clamp_min(0.0)
    hi_b = torch.minimum((pPk * B_hi).sum(dim=1), (pPk * log_inv_pi[None, :]).sum(dim=1)).clamp_min(0.0)
    z, h = 0.5 * (ap + bp), bp - ap
    vol, log_norm = h.prod(dim=1), -(lgamma_a[None, :] + a[None, :] * log_th)
    log_Hz = (a[None, None] * z[:, None, :] - z.exp()[:, None, :] * inv_th[None] + log_norm[None]).sum(dim=2)
    gamma_z = (prior[None, :] * log_Hz.exp() * (log_Hz - torch.logsumexp(log_pi[None, :] + log_Hz, dim=1, keepdim=True))).sum(dim=1)
    G = torch.maximum((a[None, None] - xa).abs(), (a[None, None] - xb).abs()).square().sum(dim=2).sqrt().amax(dim=1)
    A, B = xb.amax(dim=(1, 2)), torch.maximum(B_lo.abs(), B_hi.abs()).amax(dim=1)
    u_opt = (a[None, None].log() + log_th[None]).clamp(min=ap[:, None, :], max=bp[:, None, :])
    M_bar = (prior[None, :] * (a[None, None] * u_opt - u_opt.exp() * inv_th[None] + log_norm[None]).sum(dim=2).clamp_max(700.0).exp()).sum(dim=1)
    mid, err = vol * gamma_z, vol * M_bar * ((A + G.square()) * B + G.square()) * (h.square().sum(dim=1) / 24.0)
    ok_c = torch.isfinite(mid) & torch.isfinite(err)
    lo_r = torch.where(ok_c, torch.maximum(lo_b, (mid - err).clamp_min(0.0)), lo_b)
    hi_r = torch.where(ok_c, torch.minimum(hi_b, (mid + err).clamp_min(0.0)), hi_b)
    _EMPTY += int((hi_r < lo_r).sum().item())
    return lo_r * (1.0 - 1e-12), torch.maximum(hi_r, lo_r) * (1.0 + 1e-12)

def _enclose_331(a, theta, prior, H: float, pair_lo: float, budget: int):
    R = int(a.shape[0])
    if R == 0: return 0.0, 0.0, 0, 0.0, False
    inv_th, log_th, lgamma_a, log_pi, log_inv_pi = 1.0 / theta, theta.log(), torch.lgamma(a), prior.log(), -prior.log()
    c_lk = (a[None, None] * (log_th[None, :, :] - log_th[:, None, :])).sum(dim=2)
    m_lkj = inv_th[None, :, :] - inv_th[:, None, :]
    ap0, bp0, tail = _init_box(a, theta, prior, H, pair_lo)
    n0 = 8 if R <= 2 else 4
    grids = [torch.linspace(float(ap0[j]), float(bp0[j]), n0 + 1, dtype=torch.float64) for j in range(R)]
    idx = torch.cartesian_prod(*[torch.arange(n0) for _ in range(R)]) if R > 1 else torch.arange(n0)[:, None]
    ap = torch.stack([grids[j][idx[:, j]] for j in range(R)], dim=1)
    bp = torch.stack([grids[j][idx[:, j] + 1] for j in range(R)], dim=1)
    lo, hi = _eval_boxes(ap, bp, a, theta, inv_th, log_th, lgamma_a, prior, log_pi, log_inv_pi, c_lk, m_lkj)
    bits = torch.tensor([[((c >> j) & 1) for j in range(R)] for c in range(1 << R)], dtype=torch.float64)
    k_ch, hit = 1 << R, False
    while True:
        nc, slo, shi = int(ap.shape[0]), float(lo.sum().item()), float(hi.sum().item()) + tail
        if slo > 0.0 and (shi - slo) <= 1e-3 * slo: break
        room = (budget - nc) // (k_ch - 1)
        if nc >= budget or room <= 0: hit = True; break
        w = hi - lo; nb = min(room, max(1, min(4096, nc // 2)))
        top = torch.topk(w, k=nb).indices
        if float(w[top[0]].item()) <= 0.0: break
        keep = torch.ones(nc, dtype=torch.bool); keep[top] = False
        ap_t, bp_t, mid_t = ap[top], bp[top], 0.5 * (ap[top] + bp[top])
        ap_c = torch.where(bits[None] == 0.0, ap_t[:, None, :], mid_t[:, None, :]).reshape(-1, R)
        bp_c = torch.where(bits[None] == 0.0, mid_t[:, None, :], bp_t[:, None, :]).reshape(-1, R)
        lc, uc = _eval_boxes(ap_c, bp_c, a, theta, inv_th, log_th, lgamma_a, prior, log_pi, log_inv_pi, c_lk, m_lkj)
        ap, bp, lo, hi = torch.cat((ap[keep], ap_c), 0), torch.cat((bp[keep], bp_c), 0), torch.cat((lo[keep], lc), 0), torch.cat((hi[keep], uc), 0)
    return slo, shi, int(ap.shape[0]), ((shi - slo) / slo if slo > 0.0 else float("inf")), hit

def main() -> None:
    global _EMPTY
    _EMPTY = 0; torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    src = json.loads((REPO_ROOT / "reports/s-rq2-k3/results.json").read_text(encoding="utf-8"))
    base = json.loads(BASE_PATH.read_text(encoding="utf-8"))
    prev3_map = {(x["family"], x["T"], x["d"], x["p"], x["N"]): x["rho_cert"] for x in json.loads(PREV_2336.read_text(encoding="utf-8"))["rows"]}
    base_d2 = {(x["family"], x["T"], x["d"], x["p"], x["N"]): x for x in base["rows"] if x["D"] <= 2}
    fam_cache, enc_cache, rows, r_hist, enc_d48, san_iL, d2_pairs = {}, {}, [], {}, [], [], []
    lo_act, hi_act = {"L_pi": 0, "pair_b": 0, "enclosure": 0}, {"H": 0, "F": 0, "U_ref": 0, "enclosure": 0, "global_upper": 0}
    for i, r in enumerate(src["cells"]):
        fam, T, d, N, p = int(r["family"]), int(r["T"]), int(r["d"]), int(r["N"]), float(r["p"])
        D_dim, n_L_t = d * N, tuple(int(x) for x in r["n_L"])
        if D_dim <= 2:
            row = dict(base_d2[(fam, T, d, p, N)]); row["rho_2336"] = prev3_map[(fam, T, d, p, N)]
            rows.append(row); d2_pairs.append((fam, T, d, p, N, n_L_t)); continue
        key = (fam, T, d)
        if key not in fam_cache:
            covs, lam = s326.gmod._build_family_covs(*key)
            fam_cache[key] = (covs, lam, *s326._pairwise_divergences(covs, 0.5))
        covs, lam, kl_t, c_b_t = fam_cache[key]
        prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64); log_pi = prior.log(); H = float(-(prior * log_pi).sum())
        b_res = s326.graph_information_bounds(covs, prior, torch.tensor(n_L_t, dtype=torch.float64))
        g_up, g_rat, L_pi = float(b_res["global_upper"]), float(b_res["global_ratio"]), float(b_res["lower"])
        w_pair = (2.0 * prior[:, None] * prior[None, :] / (prior[:, None] + prior[None, :])).fill_diagonal_(0.0)
        best_hi, best_hi_src, nL_pair_lo, nL_enc_lo, nL_meta = -1.0, "H", 0.0, 0.0, {}
        for alloc in s326._allocs(T, N):
            nt = torch.tensor(alloc, dtype=torch.float64)
            kl, cb = torch.einsum("klt,t->kl", kl_t, nt), torch.einsum("klt,t->kl", c_b_t, nt)
            F_n = float(-(prior * torch.logsumexp(log_pi[None, :] - kl, dim=1)).sum())
            U_ref = float((prior[:, None] * kl).sum(dim=0).min())
            p_lo = float((w_pair * (1.0 - torch.exp(-cb)).square()).max())
            cands = {"H": H, "F": F_n, "U_ref": U_ref}
            ekey = (fam, T, d, p, alloc)
            if ekey not in enc_cache:
                a_r, th_r = _reduce_gamma(lam, alloc); R_dim = int(a_r.shape[0])
                r_hist[str(R_dim)] = r_hist.get(str(R_dim), 0) + 1
                enc_cache[ekey] = (R_dim, *_enclose_331(a_r, th_r, prior, H, p_lo, BUDGET)) if R_dim <= 3 else (R_dim, None, None, 0, float("inf"), False)
            R_dim, ilo, ihi, nbx, rw, hit = enc_cache[ekey]
            if ilo is not None: cands["enclosure"] = ihi
            if alloc == n_L_t:
                nL_pair_lo, nL_enc_lo, nL_meta = p_lo, (ilo if ilo is not None else 0.0), {"R": R_dim, "boxes": nbx, "rel_width": rw, "hit_budget": hit}
                if ilo is not None:
                    enc_d48.append({"D": D_dim, "R": R_dim, "p": p, "boxes": nbx, "rel_width": rw, "hit_budget": hit})
                    if ilo > float(r["i_L"]) + 3.0 * float(r["se_L"]):
                        san_iL.append({"family": fam, "T": T, "d": d, "N": N, "p": p, "ilo": ilo, "i_L": r["i_L"], "se_L": r["se_L"]})
            src_hi = min(cands, key=cands.get)
            if cands[src_hi] > best_hi: best_hi, best_hi_src = cands[src_hi], src_hi
        lo_cands = {"L_pi": L_pi, "pair_b": nL_pair_lo, **({"enclosure": nL_enc_lo} if nL_meta["R"] <= 3 else {})}
        src_lo = max(lo_cands, key=lo_cands.get); lo_act[src_lo] += 1
        hi_final_src = "global_upper" if g_up < best_hi else best_hi_src; hi_act[hi_final_src] += 1
        u_final = min(g_up, best_hi); rho_cert = lo_cands[src_lo] / u_final if u_final > 0.0 else 1.0
        r_hat, se_r = float(r["r_hat"]), float(r["se_r"])
        rows.append({"family": fam, "T": T, "d": d, "p": p, "N": N, "D": D_dim, "n_L": list(n_L_t), "r_hat": r_hat, "se_r": se_r,
                     "global_ratio": g_rat, "rho_cert": rho_cert, "rho_2336": prev3_map[(fam, T, d, p, N)],
                     "rho_over_r": (rho_cert / r_hat if r_hat > 0.0 else 1.0), "global_over_r": (g_rat / r_hat if r_hat > 0.0 else 1.0),
                     "lo_src": src_lo, "hi_src": hi_final_src, **nL_meta})
        if len(rows) % 100 == 0: print(f"[{len(rows)}/600] wall={time.perf_counter()-t0_w:.1f}s cpu={time.process_time()-t0_c:.1f}s encs={len(enc_cache)}", flush=True)
    san_d2_fail = 0
    for fam, T, d, p, N, n_L_t in random.Random(0).sample(d2_pairs, 20):
        covs, lam = s326.gmod._build_family_covs(fam, T, d); _, c_b_t = s326._pairwise_divergences(covs, 0.5)
        prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64); H = float(-(prior * prior.log()).sum())
        cb = torch.einsum("klt,t->kl", c_b_t, torch.tensor(n_L_t, dtype=torch.float64))
        p_lo = float(((2.0 * prior[:, None] * prior[None, :] / (prior[:, None] + prior[None, :])).fill_diagonal_(0.0) * (1.0 - torch.exp(-cb)).square()).max())
        l331, h331, _, _, _ = _enclose_331(*_reduce_gamma(lam, n_L_t), prior, H, p_lo, BUDGET)
        lb, hb, _, _ = s326._enclose(s326._diag_for_alloc(lam, n_L_t), prior, H, p_lo, 1 << 14)
        if max(l331, lb) > min(h331, hb): san_d2_fail += 1
    d48, d48_r3 = [x for x in rows if x["D"] >= 4], [x for x in enc_d48 if x["R"] <= 3]
    tot_p, r3_p = sum(r_hist.values()), sum(v for k, v in r_hist.items() if int(k) <= 3)
    med_w = statistics.median(x["rel_width"] for x in d48_r3) if d48_r3 else float("inf")
    med_a = statistics.median(x["rho_over_r"] for x in d48)
    med_b = statistics.median((x["rho_2336"] / x["r_hat"] if x["r_hat"] > 0 else 1.0) for x in d48)
    preds = {"P1": tot_p > 0 and r3_p / tot_p >= 0.90, "P2": med_w <= 1e-2, "P3": med_a >= med_b + 0.10,
             "P4": all(x["rho_cert"] <= x["r_hat"] + 3.0 * x["se_r"] for x in d48) and all(x["rho_cert"] >= x["rho_2336"] - 1e-12 for x in d48),
             "P5": min(x["rho_over_r"] for x in rows) >= 0.40}
    out = {"issue": 2341, "git_sha": s326.gmod._git_sha(REPO_ROOT), "base_results": str(BASE_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
           "budget": BUDGET, "cmd": " ".join(sys.argv), "env": {"cpu_model": _cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1},
           "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
           "empty_intersections": _EMPTY, "sanity_d2_intersect_fail": san_d2_fail, "sanity_iL_violations": san_iL,
           "r_hist": r_hist, "r_le3_frac": r3_p / tot_p if tot_p else 0.0, "d48_r3_median_rel_width": med_w,
           "d48_median_rho_over_r_before": med_b, "d48_median_rho_over_r_after": med_a,
           "predictions": preds, "lo_active": lo_act, "hi_active": hi_act, "enc_d48_nL": enc_d48, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDS:", preds, f"R<=3={r3_p}/{tot_p} med_w={med_w:.4g} d48={med_b:.4f}->{med_a:.4f} min600={min(x['rho_over_r'] for x in rows):.4f} empty={_EMPTY} d2_fail={san_d2_fail} iL_viol={len(san_iL)} wall={out['total_wall_s']:.1f}s cpu={out['total_cpu_s']:.1f}s")

if __name__ == "__main__": main()
