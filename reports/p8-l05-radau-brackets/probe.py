"""P8 / L05 probe: adaptive §337 Gauss-Radau Lanczos brackets vs a-priori K(eta) and §336(d) series (#2523)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("lr_probe", ROOT / "reports/p8-l05-lowrank-differences/probe.py")
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
make_base = _mod.make_base

EPS_LIST, N_NEIGHBORS, N_PROBES, PROBE_SEED = (0.5, 0.1), 49, 16, 33700


def k_apriori(l: float, u: float, M: float, eta: float, n: int) -> int:
    sq = math.sqrt(u / l)
    q = (sq - 1.0) / (sq + 1.0)
    k1 = math.ceil(1.0 / (1.0 - q))
    k2 = math.ceil((1.0 + max(0.0, math.log(4.0 * M / eta)) / math.log(1.0 / q)) / 2.0)
    return min(n, max(1, k1, k2))


def k_series(l: float, u: float, eps: float, n: int) -> int:
    # §336(d) (docs/P8_GATE.md L154): smallest K with r^{K+1}/((K+1)(1-r)) <= eps/(16n), r = 1 - l/u
    r = 1.0 - l / u
    if r <= 0.0:
        return 1
    log_r, target, lo, hi = math.log(r), math.log(eps / (16.0 * n)) + math.log(1.0 - r), 1, 1
    while (hi + 1) * log_r - math.log(hi + 1) > target:
        lo, hi = hi, hi * 2
    while lo < hi:
        mid = (lo + hi) // 2
        if (mid + 1) * log_r - math.log(mid + 1) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def radau_and_gauss(alpha: list[float], beta: list[float], k: int, l: float, u: float, M: float, broken: bool):
    T_k = torch.diag(torch.tensor(alpha[:k], dtype=torch.float64))
    if k > 1:
        off = torch.tensor(beta[: k - 1], dtype=torch.float64)
        T_k = T_k + torch.diag(off, 1) + torch.diag(off, -1)
    ev_g, V_g = torch.linalg.eigh(T_k)
    g_val = float(M * (V_g[0].square() * torch.log(ev_g.clamp_min(l))).sum())
    if broken:
        return g_val, g_val, g_val
    if k == 1:
        return M * math.log(l), M * math.log(u), g_val
    ev_p, V_p = torch.linalg.eigh(T_k[: k - 1, : k - 1])
    b2, res = beta[k - 2] ** 2, []
    for a in (l, u):
        diff = ev_p - a
        if float(diff.abs().min()) <= 1e-13 * u:
            res.append(g_val)
            continue
        Tt = T_k.clone()
        Tt[k - 1, k - 1] = a + b2 * float((V_p[-1].square() / diff).sum())
        ev_t, V_t = torch.linalg.eigh(Tt)
        res.append(float(M * (V_t[0].square() * torch.log(ev_t.clamp_min(l))).sum()))
    return res[0], res[1], g_val


def run_lanczos(matvec, z: torch.Tensor, max_k: int, l: float = 1.0, u: float | None = None,
                etas: tuple[float, ...] | None = None):
    n, M = z.shape[0], float(z.square().sum())
    q, V = z / math.sqrt(M), torch.empty((n, max_k), dtype=torch.float64)
    al, be, out = [], [], {}
    for k in range(1, max_k + 1):
        V[:, k - 1] = q
        w = matvec(q)
        al.append(float(torch.dot(q, w)))
        Vk = V[:, :k]
        w = w - Vk @ (Vk.T @ w)
        w = w - Vk @ (Vk.T @ w)
        b_k = float(w.norm())
        be.append(b_k)
        brk = (b_k <= 1e-12) or (k == n)
        if etas is not None and u is not None:
            rl, ru, gv = radau_and_gauss(al, be, k, l, u, M, brk)
            for eta in etas:
                if eta not in out and (brk or (ru - rl) <= eta):
                    out[eta] = {"K": k, "R_l": rl, "R_u": ru, "G": gv, "broken": brk}
            if len(out) == len(etas) or brk:
                for eta in etas:
                    out.setdefault(eta, {"K": k, "R_l": rl, "R_u": ru, "G": gv, "broken": brk})
                return out
        elif brk:
            break
        q = w / b_k
    return out if etas is not None else (al, be)


def eval_from_tridiag(al: list[float], be: list[float], l: float, u: float, M: float, etas: tuple[float, ...]):
    out: dict[float, dict] = {}
    for k in range(1, len(al) + 1):
        brk = (k == len(al))
        rl, ru, gv = radau_and_gauss(al, be, k, l, u, M, brk)
        for eta in etas:
            if eta not in out and (brk or (ru - rl) <= eta):
                out[eta] = {"K": k, "R_l": rl, "R_u": ru, "G": gv, "broken": brk}
        if len(out) == len(etas):
            break
    return out


def oracle_o3() -> dict:
    X = torch.diag(torch.tensor([1.0, 4.0], dtype=torch.float64))
    z = torch.tensor([1.0, 1.0], dtype=torch.float64)
    r1 = run_lanczos(lambda v: X @ v, z, 1, 1.0, 4.0, (1e9,))[1e9]
    r2 = run_lanczos(lambda v: X @ v, z, 2, 1.0, 4.0, (1e-12,))[1e-12]
    ok = (abs(r1["R_l"]) <= 1e-12 and abs(r1["R_u"] - 2.0 * math.log(4.0)) <= 1e-12
          and r2["K"] == 2 and r2["broken"] and abs(r2["G"] - math.log(4.0)) <= 1e-12)
    return {"pass": ok, "K1_Rl": r1["R_l"], "K1_Ru": r1["R_u"], "K2_broken": r2["broken"], "K2_G": r2["G"]}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o3 = oracle_o3()
    assert o3["pass"], f"O3 FAIL: {o3}"
    o1_viols = o2_viols = o4_viols = 0
    o1_max_margin = o4_max_excess = 0.0
    etas, rows = tuple(e / 16.0 for e in EPS_LIST), []

    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2 = U.shape[0], U.shape[1], 1.0 / s2
        k_sel, q_idx = int(w0.sum()), r_list.index(4)
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        col_n2 = U.square().sum(dim=0)
        U_A = U[:, sel]
        u_A = 1.0 + inv_s2 * float((w0 * col_n2).sum())
        ev_A, V_A = torch.linalg.eigh(inv_s2 * (U_A @ U_A.T))
        g_p = torch.Generator().manual_seed(PROBE_SEED)
        Z = torch.randint(0, 2, (n, N_PROBES), generator=g_p, dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        truth_A = ((V_A.T @ Z).square() * torch.log1p(ev_A.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
        A_lan = [run_lanczos(lambda v, Ua=U_A: v + inv_s2 * (Ua @ (Ua.T @ v)), Z[:, p], n) for p in range(N_PROBES)]
        acc = {e: {"kA": [], "kQ": [], "kAp": [], "kSer": [], "widths": [], "kappas": [], "brkA": 0, "brkQ": 0}
               for e in EPS_LIST}

        for j in range(1, N_NEIGHBORS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            out_i, in_i = sel[torch.randperm(k_sel, generator=g)[:4]], unsel[torch.randperm(m - k_sel, generator=g)[:4]]
            wj = w0.clone(); wj[out_i] = 0.0; wj[in_i] = 1.0
            U_Q = U[:, torch.nonzero(wj).flatten()]
            u_pair = max(u_A, 1.0 + inv_s2 * float((wj * col_n2).sum()))
            ev_Q, V_Q = torch.linalg.eigh(inv_s2 * (U_Q @ U_Q.T))
            truth_Q = ((V_Q.T @ Z).square() * torch.log1p(ev_Q.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)
            k_aps = {e: k_apriori(1.0, u_pair, float(n), e / 16.0, n) for e in EPS_LIST}
            k_sers = {e: k_series(1.0, u_pair, e, n) for e in EPS_LIST}
            mv_Q = lambda v, Uq=U_Q: v + inv_s2 * (Uq @ (Uq.T @ v))

            for p in range(N_PROBES):
                res_A = eval_from_tridiag(A_lan[p][0], A_lan[p][1], 1.0, u_pair, float(n), etas)
                res_Q = run_lanczos(mv_Q, Z[:, p], max(k_aps.values()), 1.0, u_pair, etas)
                t_diff = float(truth_Q[p] - truth_A[p])
                for e in EPS_LIST:
                    ra, rq = res_A[e / 16.0], res_Q[e / 16.0]
                    lo, hi = rq["R_l"] - ra["R_u"], rq["R_u"] - ra["R_l"]
                    tol = 1e-9 * max(1.0, abs(t_diff))
                    if t_diff < lo - tol or t_diff > hi + tol:
                        o1_viols += 1
                        raise AssertionError(f"O1 FAIL {bname} j={j} p={p} eps={e}: {t_diff} not in [{lo}, {hi}]")
                    o1_max_margin = max(o1_max_margin, lo - t_diff, t_diff - hi)
                    if ra["K"] > k_aps[e] or rq["K"] > k_aps[e]:
                        o2_viols += 1
                        raise AssertionError(f"O2 FAIL {bname} j={j} p={p} eps={e}: K=({ra['K']},{rq['K']}) > {k_aps[e]}")
                    if bname in ("B1", "B2"):
                        exc = abs((rq["G"] - ra["G"]) - t_diff) - (hi - lo)
                        o4_max_excess = max(o4_max_excess, exc)
                        if exc > 1e-9 * max(1.0, abs(t_diff)):
                            o4_viols += 1
                    st = acc[e]
                    st["kA"].append(ra["K"]); st["kQ"].append(rq["K"]); st["kAp"].append(k_aps[e])
                    st["kSer"].append(k_sers[e]); st["widths"].append(hi - lo); st["kappas"].append(u_pair)
                    st["brkA"] += int(ra["broken"]); st["brkQ"] += int(rq["broken"])

        for e in EPS_LIST:
            st = acc[e]
            k_all, tot_ad, tot_ap, tot_ser = st["kA"] + st["kQ"], sum(st["kA"]) + sum(st["kQ"]), 2 * sum(st["kAp"]), 2 * sum(st["kSer"])
            rows.append({
                "base": bname, "eps": e, "n": n, "kappa_median": statistics.median(st["kappas"]),
                "kappa_max": max(st["kappas"]), "K_adapt_median": statistics.median(k_all), "K_adapt_max": max(k_all),
                "K_apriori_median": statistics.median(st["kAp"]), "K_apriori_max": max(st["kAp"]),
                "K_series_median": statistics.median(st["kSer"]), "K_series_max": max(st["kSer"]),
                "matvecs_adaptive": tot_ad, "matvecs_apriori": tot_ap, "matvecs_series": tot_ser,
                "ratio_adapt_to_series": tot_ad / tot_ser, "ratio_adapt_to_apriori": tot_ad / tot_ap,
                "max_pair_width": max(st["widths"]), "breakdowns_A": st["brkA"], "breakdowns_Q": st["brkQ"],
            })
            print(f"{bname} eps={e}: K_ad med={rows[-1]['K_adapt_median']:.1f} max={rows[-1]['K_adapt_max']} "
                  f"K_ap={rows[-1]['K_apriori_max']} K_ser={rows[-1]['K_series_max']} "
                  f"ad/ser={rows[-1]['ratio_adapt_to_series']:.3e}", flush=True)

    o_ok = (o1_viols == 0 and o2_viols == 0 and o3["pass"] and o4_viols == 0)
    go = o_ok and all(r["ratio_adapt_to_series"] <= 0.1 for r in rows if r["base"] in ("L1", "L2"))
    decision = "FAIL" if not o_ok else ("RADAU-GO" if go else "RADAU-NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"probes": PROBE_SEED, "swaps": "100000 + 10000*f + 1000*q + j (r=4, j=1..49)"},
        "oracles": {"O1_violations": o1_viols, "O1_max_margin": o1_max_margin, "O2_violations": o2_viols,
                    "O3": o3, "O4_violations": o4_viols, "O4_max_excess": o4_max_excess},
        "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} o1={o1_viols} o2={o2_viols} o3={o3['pass']} o4={o4_viols} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
