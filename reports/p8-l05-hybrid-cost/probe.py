"""P8 / L05 probe: real-matvec cost of §336 hybrid capacitance + probed-remainder certificates (#2516)."""
from __future__ import annotations

import importlib.util, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("lowrank_probe", ROOT / "reports/p8-l05-lowrank-differences/probe.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
apply_a, make_base = _mod.apply_a, _mod.make_base

DELTA, EPS_LIST, GAMMAS, N_CAND = 0.05, (0.5, 0.1), (1e-3, 1e-2, 1e-1), 10
TAUS = tuple(10.0 ** (-p) for p in range(2, 13))
Q_GRID_LARGE, Q_GRID_B1 = (0, 4, 16, 64, 256, 1024, 2000), (0, 4, 16, 32, 64, 80)


def cg_solve_per_col(U_S: torch.Tensor, inv_s2: float, B_rhs: torch.Tensor, tau: float, max_iter: int = 2000):
    X, R, P = torch.zeros_like(B_rhs), B_rhs.clone(), B_rhs.clone()
    rr = R.square().sum(dim=0)
    active, col_iters = rr.sqrt() > tau, torch.zeros(B_rhs.shape[1], dtype=torch.int64)
    for _ in range(max_iter):
        if not bool(active.any()):
            break
        idx = torch.nonzero(active).flatten()
        col_iters[idx] += 1
        Pa = P[:, idx]
        AP = apply_a(U_S, inv_s2, Pa)
        pAp, rr_a = (Pa * AP).sum(dim=0), rr[idx]
        alpha = torch.where(pAp > 0.0, rr_a / pAp.clamp_min(1e-300), 0.0)
        X[:, idx] = X[:, idx] + Pa * alpha.unsqueeze(0)
        R[:, idx] = R[:, idx] - AP * alpha.unsqueeze(0)
        rr_new = R[:, idx].square().sum(dim=0)
        beta = torch.where(rr_a > 0.0, rr_new / rr_a.clamp_min(1e-300), 0.0)
        rr[idx], still = rr_new, rr_new.sqrt() > tau
        P[:, idx] = torch.where(still.unsqueeze(0), R[:, idx] + Pa * beta.unsqueeze(0), 0.0)
        if not bool(still.all()):
            done = idx[~still]
            r_true = B_rhs[:, done] - apply_a(U_S, inv_s2, X[:, done])
            rt2 = r_true.square().sum(dim=0)
            reopen = rt2.sqrt() > tau
            if bool(reopen.any()):
                ro = done[reopen]
                R[:, ro], P[:, ro], rr[ro] = r_true[:, reopen], r_true[:, reopen], rt2[reopen]
            active[done] = reopen
    rho = (B_rhs - apply_a(U_S, inv_s2, X)).norm(dim=0)
    G_full = B_rhs.T @ X
    return 0.5 * (G_full + G_full.T), rho, col_iters


def min_log_terms(u_x: float, eps: float, n: int) -> int:
    if u_x <= 1.0 + 1e-15:
        return 1
    target, log_r, log_1mr = math.log(eps / (16.0 * n)), math.log1p(-1.0 / u_x), -math.log(u_x)
    ok = lambda K: (K + 1) * log_r - math.log(K + 1) - log_1mr <= target
    lo, hi = 1, 1
    while not ok(hi):
        lo, hi = hi, hi * 2
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid + 1, hi)
    return lo


def make_candidates(U: torch.Tensor, w0: torch.Tensor, b_n2: torch.Tensor, b_idx: int, c_idx: int, gamma: float):
    m, k, cands = U.shape[1], int(w0.sum().item()), []
    for j in range(N_CAND):
        g = torch.rand(m, generator=torch.Generator().manual_seed(200000 + 1000 * b_idx + 100 * c_idx + j), dtype=torch.float64)
        wj = (1.0 - gamma) * w0 + gamma * (k * g / g.sum())
        dw = wj - w0
        h = dw.abs() * b_n2
        order = torch.argsort(h, descending=True)
        tail = torch.cat([h[order].flip(0).cumsum(0).flip(0), torch.zeros(1, dtype=torch.float64)])
        cands.append({"w": wj, "dw": dw, "h": h, "order": order, "tail": tail})
    return cands


def bracket_d1(G_sym: torch.Tensor, rho_B: torch.Tensor, dw: torch.Tensor, h: torch.Tensor, t1: torch.Tensor):
    nz = t1[dw[t1] != 0.0]
    if nz.numel() == 0:
        return 0.0, 0.0
    adw = dw[nz].abs()
    rt = adw.sqrt()
    G_sub = G_sym.index_select(0, nz).index_select(1, nz)
    E_hat = (rt.unsqueeze(1) * G_sub) * rt.unsqueeze(0) + torch.diag(torch.sign(dw[nz]))
    eta = math.sqrt(float(h[nz].sum())) * math.sqrt(float((adw * rho_B[nz].square()).sum()))
    lam = torch.linalg.eigvalsh(E_hat).abs()
    if float(lam.min()) <= eta:
        return None
    return float(torch.log(lam - eta).sum()), float(torch.log(lam + eta).sum())


def probe_s(f2_max: float, eps: float) -> int:
    if f2_max <= 0.0:
        return 0
    t = eps / 4.0
    return max(1, math.ceil(math.log(2.0 * N_CAND / DELTA) * (8.0 * f2_max * f2_max + 8.0 * t * f2_max) / (t * t)))


def mat_log_spd(M: torch.Tensor):
    ev, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * ev.clamp_min(1e-300).log().unsqueeze(0)) @ V.T, float(ev.min())


def split_weights(w0: torch.Tensor, c: dict, q1: int) -> torch.Tensor:
    wA = w0.clone()
    if q1 > 0:
        t1 = c["order"][:q1]
        wA[t1] = c["w"][t1]
    return wA


def eval_base(bname: str, b_idx: int, q_grid: tuple[int, ...]):
    U, w0, s2, _ = make_base(bname)
    n, m, inv_s2 = U.shape[0], U.shape[1], 1.0 / s2
    U_S, B, b_n2 = U[:, torch.nonzero(w0).flatten()], U * math.sqrt(inv_s2), inv_s2 * U.square().sum(dim=0)
    cg_cache = {tau: cg_solve_per_col(U_S, inv_s2, B, tau) for tau in TAUS}
    print(f"[{bname}] CG done across {len(TAUS)} taus", flush=True)
    ld_P = float(torch.linalg.slogdet(torch.eye(n, dtype=torch.float64) + inv_s2 * (U_S @ U_S.T)).logabsdet) if bname in ("B1", "L1") else None
    o1, o2, o3, tables = {"min_eig_A": float("inf"), "max_f2_viol": 0.0, "checks": 0}, {"max_viol": 0.0, "checks": 0}, None, {}

    for c_idx, gamma in enumerate(GAMMAS):
        cands = make_candidates(U, w0, b_n2, b_idx, c_idx, gamma)
        log_Qs = []
        if bname == "B1":
            for c in cands:
                lQ, _ = mat_log_spd(torch.eye(n, dtype=torch.float64) + B @ (c["w"].unsqueeze(1) * B.T))
                log_Qs.append(lQ)
                for q1 in range(m + 1):
                    wA = split_weights(w0, c, q1)
                    lA, min_ev = mat_log_spd(torch.eye(n, dtype=torch.float64) + B @ (wA.unsqueeze(1) * B.T))
                    M = lQ - lA
                    o1["min_eig_A"] = min(o1["min_eig_A"], min_ev)
                    o1["max_f2_viol"] = max(o1["max_f2_viol"], float((M - torch.diag(torch.diagonal(M))).norm()) - float(c["tail"][q1]))
                    o1["checks"] += 1

        o2_j_max = N_CAND if bname == "B1" else (2 if bname == "L1" else 0)
        d1_dense = {
            (q1, j): (0.0 if q1 == 0 else float(torch.linalg.slogdet(torch.eye(n, dtype=torch.float64) + B @ (split_weights(w0, cands[j], q1).unsqueeze(1) * B.T)).logabsdet) - ld_P)
            for q1 in q_grid for j in range(o2_j_max)
        }

        br_info = {0: {eps: {"tau": None, "d1_cost": 0, "union_size": 0} for eps in EPS_LIST}}
        for q1 in q_grid:
            if q1 == 0:
                continue
            union_cols = sorted({int(x) for c in cands for x in c["order"][:q1].tolist()})
            u_idx, per_eps = torch.tensor(union_cols, dtype=torch.int64), {eps: None for eps in EPS_LIST}
            for tau in TAUS:
                need_eps = any(per_eps[e] is None for e in EPS_LIST)
                if not need_eps and o2_j_max == 0:
                    break
                G_sym, rho_B, col_iters = cg_cache[tau]
                j_end = N_CAND if need_eps else o2_j_max
                max_w, all_ok = 0.0, True
                for j in range(j_end):
                    if not all_ok and j >= o2_j_max:
                        break
                    c = cands[j]
                    br = bracket_d1(G_sym, rho_B, c["dw"], c["h"], c["order"][:q1])
                    if br is None:
                        all_ok = False
                    else:
                        L1, U1 = br
                        max_w = max(max_w, U1 - L1)
                        if (q1, j) in d1_dense:
                            d1_ex = d1_dense[(q1, j)]
                            o2["max_viol"] = max(o2["max_viol"], max(L1 - d1_ex, d1_ex - U1, 0.0))
                            o2["checks"] += 1
                if need_eps and all_ok:
                    d1_cost = int(col_iters[u_idx].sum().item()) + len(union_cols)
                    for eps in EPS_LIST:
                        if per_eps[eps] is None and max_w <= eps / 4.0:
                            per_eps[eps] = {"tau": tau, "d1_cost": d1_cost, "union_size": len(union_cols), "max_width": max_w}
            br_info[q1] = per_eps

        for eps in EPS_LIST:
            rows = []
            for q1 in q_grid:
                f2_max = max(float(c["tail"][q1]) for c in cands)
                s, k_sum, ka_max, kq_max = probe_s(f2_max, eps), 0, 0, 0
                if s > 0:
                    for c in cands:
                        kA = min_log_terms(1.0 + float((split_weights(w0, c, q1) * b_n2).sum()), eps, n)
                        kQ = min_log_terms(1.0 + float((c["w"] * b_n2).sum()), eps, n)
                        k_sum += kA + kQ
                        ka_max, kq_max = max(ka_max, kA), max(kq_max, kQ)
                bi, p_cost = br_info[q1][eps], s * k_sum
                d_cost = None if bi is None else bi["d1_cost"]
                rows.append({"q1": q1, "f2_max": f2_max, "s": s, "kA_max": ka_max, "kQ_max": kq_max,
                             "probe_cost": p_cost, "d1_tau": None if bi is None else bi["tau"],
                             "d1_cost": d_cost, "total_cost": None if d_cost is None else d_cost + p_cost})
            finite = [r for r in rows if r["total_cost"] is not None]
            best = min(finite, key=lambda r: r["total_cost"]) if finite else None
            c0, cm = rows[0]["total_cost"], rows[-1]["total_cost"]
            ratio = (best["total_cost"] / min(c0, cm)) if (best and c0 is not None and cm is not None) else None
            tables[f"g={gamma:g}_e={eps:g}"] = {
                "gamma": gamma, "eps": eps, "C_0": c0, "C_max": cm,
                "best_q1": None if best is None else best["q1"], "best_C": None if best is None else best["total_cost"],
                "ratio_to_min_pure": ratio, "rows": rows,
            }
            if bname == "B1" and gamma == 1e-1 and eps == 0.5 and best is not None:
                q_star, s_star, t = best["q1"], best["s"], eps / 4.0
                if s_star == 0:
                    o3 = {"q1": q_star, "s": 0, "reps": 1000, "exceed_freq": 0.0, "pass": True}
                else:
                    Ms = [log_Qs[j] - mat_log_spd(torch.eye(n, dtype=torch.float64) + B @ (split_weights(w0, c, q_star).unsqueeze(1) * B.T))[0] for j, c in enumerate(cands)]
                    Ms_t = torch.stack(Ms, dim=0)
                    D2_t = torch.tensor([float(torch.diagonal(M).sum()) for M in Ms], dtype=torch.float64)
                    gen, exc = torch.Generator().manual_seed(2516), 0
                    for _ in range(1000):
                        Z = torch.randint(0, 2, (s_star, n), generator=gen, dtype=torch.float64) * 2.0 - 1.0
                        if float((torch.einsum("sn,jnm,sm->j", Z, Ms_t, Z) / float(s_star) - D2_t).abs().max()) > t:
                            exc += 1
                    o3 = {"q1": q_star, "s": s_star, "reps": 1000, "exceed_freq": exc / 1000.0, "pass": exc / 1000.0 <= DELTA}
        print(f"[{bname}] gamma={gamma:g} done", flush=True)

    return {"tables": tables, "o1": o1, "o2": o2, "o3": o3}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    b1, l1, l2 = eval_base("B1", 2, Q_GRID_B1), eval_base("L1", 0, Q_GRID_LARGE), eval_base("L2", 1, Q_GRID_LARGE)
    o1_pass = (b1["o1"]["max_f2_viol"] <= 1e-12) and (b1["o1"]["min_eig_A"] >= 1.0 - 1e-10)
    o2_max = max(b1["o2"]["max_viol"], l1["o2"]["max_viol"])
    o2_pass, o3_pass = o2_max <= 1e-9, bool(b1["o3"] and b1["o3"]["pass"])
    go = any(t["ratio_to_min_pure"] is not None and t["ratio_to_min_pure"] <= 0.1 for res in (l1, l2) for t in res["tables"].values())
    decision = "FAIL" if not (o1_pass and o2_pass) else ("GO" if go else "NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"candidates": "200000 + 1000*b + 100*c + j", "O3": 2516},
        "oracles": {"O1": o1_pass, "O1_B1": b1["o1"], "O2": o2_pass, "O2_max_viol": o2_max, "O2_B1": b1["o2"], "O2_L1": l1["o2"], "O3": o3_pass, "O3_B1": b1["o3"]},
        "decision": decision, "L1": l1["tables"], "L2": l2["tables"], "B1": b1["tables"],
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} o1={o1_pass} o2={o2_pass}({o2_max:.2e}) o3={b1['o3']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
