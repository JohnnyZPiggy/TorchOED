"""Gate §326 certified small-N regret ratio on the 600 frozen K=3 cells (#2304)."""
from __future__ import annotations

import importlib.util, itertools, json, math, platform, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]

from torchoed.causal import _pairwise_divergences, graph_information_bounds

spec = importlib.util.spec_from_file_location("rq2_global_run", REPO_ROOT / "reports/s-rq2-k3-global/run.py")
gmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gmod)

SRC_RESULTS = REPO_ROOT / "reports/s-rq2-k3/results.json"
OUT_DIR = Path(__file__).resolve().parent
D2_BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else (1 << 20)


def _allocs(T: int, N: int) -> list[tuple[int, ...]]:
    return [tuple(pts[i + 1] - pts[i] - 1 for i in range(T))
            for bars in itertools.combinations(range(N + T - 1), T - 1)
            for pts in [(-1, *bars, N + T - 1)]]


def _eval_cells(z: torch.Tensor, h: torch.Tensor, diag: torch.Tensor, prior: torch.Tensor,
                log_inv_pi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    D = z.shape[1]
    a = float(diag.min().item())
    inv_d = 1.0 / diag  # (K, D)
    c_k = (2.0 * math.pi) ** (-0.5 * D) * diag.prod(dim=1).rsqrt()  # (K,)
    r = (math.sqrt(D) * 0.5) * h  # (C,)
    z_inv = z[:, None, :] * inv_d[None, :, :]  # (C, K, D)
    v = (z_inv * z[:, None, :]).sum(dim=2)  # (C, K)
    e = 2.0 * r[:, None] * z_inv.square().sum(dim=2).sqrt() + (r[:, None].square() / a)
    lk = c_k[None, :] * torch.exp(-0.5 * (v + e))
    uk = c_k[None, :] * torch.exp(-0.5 * (v - e).clamp_min(0.0))
    ml = (lk * prior[None, :]).sum(dim=1, keepdim=True)
    mu = (uk * prior[None, :]).sum(dim=1, keepdim=True)
    pl, pu = prior[None, :] * lk, prior[None, :] * uk
    # Safe endpoint products of [pl, pu] x [log(lk/mu), log(uk/ml)]
    # When ml == 0 and uk > 0, log(uk/ml) = +inf so hi falls back to the §326 (c) cap.
    gl = torch.where((lk > 0) & (mu > 0), torch.log((lk / mu).clamp_min(1e-300)), torch.zeros_like(lk))
    gu = torch.where(ml > 0, torch.log((uk / ml).clamp_min(1e-300)), torch.full_like(lk, float("inf")))
    p1 = torch.where(lk > 0, pl * gl, torch.zeros_like(lk))
    p2 = torch.where((lk > 0) & (ml > 0), pl * gu, torch.where(lk > 0, torch.full_like(lk, float("inf")), torch.zeros_like(lk)))
    p3 = torch.where(uk > 0, pu * gl, torch.zeros_like(lk))
    p4 = torch.where((uk > 0) & (ml > 0), pu * gu, torch.where(uk > 0, torch.full_like(lk, float("inf")), torch.zeros_like(lk)))
    lo_k = torch.where((lk > 0) & (mu > 0), torch.minimum(torch.minimum(p1, p2), torch.minimum(p3, p4)), torch.zeros_like(lk))
    hi_k = torch.where(uk > 0, torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4)), torch.zeros_like(lk))
    cap = (pu * log_inv_pi[None, :]).sum(dim=1)
    vol = h.pow(D)
    lo_sum = torch.where((lk > 0).all(dim=1), lo_k.sum(dim=1).clamp_min(0.0), torch.zeros(z.shape[0], dtype=z.dtype))
    lo = vol * lo_sum * (1.0 - 1e-12)
    hi = vol * torch.minimum(hi_k.sum(dim=1), cap).clamp_min(0.0) * (1.0 + 1e-12)
    return lo, hi


def _enclose(diag: torch.Tensor, prior: torch.Tensor, H: float, pair_lo: float, budget: int) -> tuple[float, float, int, float]:
    D = int(diag.shape[1])
    b = float(diag.max().item())
    target = max(1e-6 * pair_lo, 1e-30)
    R = math.sqrt(max(0.0, -2.0 * b * math.log(min(1.0, target / (2.0 * D * H)))))
    R = max(R, math.sqrt(b) * 1e-3)
    tail = 2.0 * D * H * math.exp(-R * R / (2.0 * b))
    log_inv_pi = -prior.log()
    n0 = 64 if D == 1 else 8
    step = 2.0 * R / n0
    grid1 = torch.linspace(-R + 0.5 * step, R - 0.5 * step, n0, dtype=torch.float64)
    z = grid1[:, None] if D == 1 else torch.cartesian_prod(grid1, grid1)
    h = torch.full((z.shape[0],), step, dtype=torch.float64)
    lo, hi = _eval_cells(z, h, diag, prior, log_inv_pi)
    offs = torch.tensor([[-0.25], [0.25]] if D == 1 else [[-0.25, -0.25], [-0.25, 0.25], [0.25, -0.25], [0.25, 0.25]], dtype=torch.float64)
    k_ch = offs.shape[0]
    while z.shape[0] < budget:
        slo, shi = float(lo.sum().item()), float(hi.sum().item())
        if slo > 0.0 and (shi - slo) <= 1e-3 * slo:
            break
        w = hi - lo
        room = (budget - z.shape[0]) // (k_ch - 1)
        if room <= 0:
            break
        nb = min(room, max(1, min(4096, z.shape[0] // 2)))
        top = torch.topk(w, k=nb).indices
        if float(w[top[0]].item()) <= 0.0:
            break
        keep = torch.ones(z.shape[0], dtype=torch.bool); keep[top] = False
        zp, hp = z[top], h[top]
        zc = (zp[:, None, :] + hp[:, None, None] * offs[None, :, :]).reshape(-1, D)
        hc = (0.5 * hp)[:, None].expand(-1, k_ch).reshape(-1)
        lc, uc = _eval_cells(zc, hc, diag, prior, log_inv_pi)
        z, h = torch.cat((z[keep], zc), 0), torch.cat((h[keep], hc), 0)
        lo, hi = torch.cat((lo[keep], lc), 0), torch.cat((hi[keep], uc), 0)
    ilo = float(lo.sum().item())
    ihi = float(hi.sum().item()) + tail
    rel_w = (ihi - ilo) / ilo if ilo > 0.0 else float("inf")
    return ilo, ihi, int(z.shape[0]), rel_w


def _diag_for_alloc(lam: torch.Tensor, alloc: tuple[int, ...]) -> torch.Tensor:
    parts = [lam[:, t, :].repeat(1, c) for t, c in enumerate(alloc) if c > 0]
    return torch.cat(parts, dim=1)


def main() -> None:
    torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    src = json.loads(SRC_RESULTS.read_text(encoding="utf-8"))
    fam_cache: dict[tuple[int, int, int], tuple] = {}
    enc_cache: dict[tuple, tuple[float, float, int, float]] = {}
    rows, enc_widths, sanity_viol = [], [], []
    lo_act = {"L_pi": 0, "pair_b": 0, "enclosure": 0}
    hi_act = {"H": 0, "F": 0, "U_ref": 0, "enclosure": 0, "global_upper": 0}
    for i, r in enumerate(src["cells"]):
        fam, T, d, N, p = int(r["family"]), int(r["T"]), int(r["d"]), int(r["N"]), float(r["p"])
        key = (fam, T, d)
        if key not in fam_cache:
            covs, lam = gmod._build_family_covs(*key)
            kl_t, c_b_t = _pairwise_divergences(covs, 0.5)
            fam_cache[key] = (covs, lam, kl_t, c_b_t)
        covs, lam, kl_t, c_b_t = fam_cache[key]
        prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64)
        log_pi = prior.log()
        H = float(-(prior * log_pi).sum().item())
        n_L_t = tuple(int(x) for x in r["n_L"])
        b_res = graph_information_bounds(covs, prior, torch.tensor(n_L_t, dtype=torch.float64))
        g_up, g_rat = float(b_res["global_upper"].item()), float(b_res["global_ratio"].item())
        L_pi = float(b_res["lower"].item())
        D_dim = d * N
        w_pair = 2.0 * prior[:, None] * prior[None, :] / (prior[:, None] + prior[None, :])
        w_pair.fill_diagonal_(0.0)
        best_hi, best_hi_src = -1.0, "H"
        nL_pair_lo, nL_enc_lo = 0.0, 0.0
        for alloc in _allocs(T, N):
            nt = torch.tensor(alloc, dtype=torch.float64)
            kl = torch.einsum("klt,t->kl", kl_t, nt)
            cb = torch.einsum("klt,t->kl", c_b_t, nt)
            F_n = float(-(prior * torch.logsumexp(log_pi[None, :] - kl, dim=1)).sum().item())
            U_ref = float((prior[:, None] * kl).sum(dim=0).min().item())
            p_lo = float((w_pair * (1.0 - torch.exp(-cb)).square()).max().item())
            cands = {"H": H, "F": F_n, "U_ref": U_ref}
            if D_dim <= 2:
                ekey = (fam, T, d, p, alloc, D2_BUDGET)
                if ekey not in enc_cache:
                    enc_cache[ekey] = _enclose(_diag_for_alloc(lam, alloc), prior, H, p_lo, (1 << 16) if D_dim == 1 else D2_BUDGET)
                ilo, ihi, ncells, rw = enc_cache[ekey]
                cands["enclosure"] = ihi
                if alloc == n_L_t:
                    nL_enc_lo = ilo
                    enc_widths.append({"D": D_dim, "p": p, "cells": ncells, "rel_width": rw, "family": fam, "T": T, "d": d, "N": N})
                    if ilo > float(r["i_L"]) + 3.0 * float(r["se_L"]):
                        sanity_viol.append({"family": fam, "T": T, "d": d, "N": N, "p": p, "ilo": ilo, "i_L": r["i_L"], "se_L": r["se_L"]})
            if alloc == n_L_t:
                nL_pair_lo = p_lo
            src_hi = min(cands, key=cands.get)
            val_hi = cands[src_hi]
            if val_hi > best_hi:
                best_hi, best_hi_src = val_hi, src_hi
        lo_cands = {"L_pi": L_pi, "pair_b": nL_pair_lo}
        if D_dim <= 2:
            lo_cands["enclosure"] = nL_enc_lo
        src_lo = max(lo_cands, key=lo_cands.get)
        lo_act[src_lo] += 1
        hi_final_src = "global_upper" if g_up < best_hi else best_hi_src
        hi_act[hi_final_src] += 1
        u_final = min(g_up, best_hi)
        rho_cert = lo_cands[src_lo] / u_final if u_final > 0.0 else 1.0
        r_hat, se_r = float(r["r_hat"]), float(r["se_r"])
        rows.append({"family": fam, "T": T, "d": d, "p": p, "N": N, "D": D_dim, "n_L": list(n_L_t),
                     "r_hat": r_hat, "se_r": se_r, "global_ratio": g_rat, "rho_cert": rho_cert,
                     "rho_over_r": rho_cert / r_hat if r_hat > 0.0 else 1.0,
                     "global_over_r": g_rat / r_hat if r_hat > 0.0 else 1.0,
                     "lo_src": src_lo, "hi_src": hi_final_src})
        if (i + 1) % 100 == 0:
            print(f"[{i+1}/600] wall={time.perf_counter()-t0_w:.1f}s cpu={time.process_time()-t0_c:.1f}s encs={len(enc_cache)}", flush=True)
    priors = [1e-4, 1e-3, 1e-2, 0.1, 1.0 / 3.0]
    per_p = []
    for p in priors:
        sub = [x for x in rows if abs(x["p"] - p) < 1e-12]
        rr = torch.tensor([x["rho_over_r"] for x in sub], dtype=torch.float64)
        gr = torch.tensor([x["global_over_r"] for x in sub], dtype=torch.float64)
        w = min(sub, key=lambda x: x["rho_over_r"])
        per_p.append({"p": p, "cells": len(sub), "median_rho_over_r": float(rr.median()), "min_rho_over_r": float(rr.min()),
                      "median_global_over_r": float(gr.median()), "min_global_over_r": float(gr.min()),
                      "worst_cell": {k: w[k] for k in ("family", "T", "d", "N", "r_hat", "rho_cert", "global_ratio", "rho_over_r", "lo_src", "hi_src")}})
    w22 = next(x for x in rows if x["family"] == 22 and x["T"] == 3 and x["d"] == 1 and x["N"] == 1 and abs(x["p"] - 1e-4) < 1e-12)
    preds = {"P1": per_p[0]["median_rho_over_r"] >= 0.35, "P2": all(x["rho_cert"] <= x["r_hat"] + 3.0 * x["se_r"] for x in rows),
             "P3": w22["rho_cert"] >= 0.9, "P4": all(x["rho_cert"] >= x["global_ratio"] - 1e-12 for x in rows)}
    out = {"issue": 2304, "git_sha": gmod._git_sha(REPO_ROOT), "d2_budget": D2_BUDGET,
           "env": {"cpu_model": platform.processor(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1},
           "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
           "predictions": preds, "worst_2151_cell": w22, "lo_active": lo_act, "hi_active": hi_act,
           "sanity_violations": sanity_viol, "enc_widths": enc_widths, "per_p": per_p, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDS:", preds, "wall:", round(out["total_wall_s"], 2), "cpu:", round(out["total_cpu_s"], 2), "sanity_viol:", len(sanity_viol), "w22:", w22)


if __name__ == "__main__":
    main()
