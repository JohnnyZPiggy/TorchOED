"""P8 / L05 probe: second-order ([Math] #2499) vs first-order (§338) swap brackets + A1 structured diagnostic (#2533)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
EPS_LIST, N_SWAPS, MAX_ITER = (0.5, 0.1), 49, 2000
I4 = torch.eye(4, dtype=torch.float64)


def load_make_base():
    spec = importlib.util.spec_from_file_location("lr_probe", ROOT / "reports/p8-l05-lowrank-differences/probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.make_base


def block_brackets(V: torch.Tensor, X: torch.Tensor, AX: torch.Tensor, R: torch.Tensor):
    I = torch.eye(V.shape[1], dtype=torch.float64)
    G_hat = 0.5 * (V.T @ X + X.T @ V)
    C = 0.5 * ((V.T @ X + X.T @ V - X.T @ AX) + (V.T @ X + X.T @ V - X.T @ AX).T)
    mu_h = torch.linalg.eigvalsh(I + G_hat)
    vn, rn = V.norm(dim=0), R.norm(dim=0)
    eta = float(torch.maximum(vn[:, None] * rn[None, :], vn[None, :] * rn[:, None]).norm())
    l1 = float(torch.log((mu_h - eta).clamp_min(1.0)).sum())
    u1 = float(torch.log((mu_h + eta).clamp_min(1e-300)).sum())
    mu = torch.linalg.eigvalsh(I + C)
    l2 = float(torch.log(mu.clamp_min(1.0)).sum())
    RtR = R.T @ R
    rho_f2 = float(R.square().sum())
    rho_22 = float(torch.linalg.eigvalsh(RtR).max().clamp_min(0.0))
    u2_f = float(torch.log((mu + rho_f2).clamp_min(1e-300)).sum())
    u2_s = float(torch.log((mu + rho_22).clamp_min(1e-300)).sum())
    u_m = float(torch.log(torch.linalg.eigvalsh(I + C + RtR).clamp_min(1e-300)).sum())
    return l1, u1, l2, u2_f, u2_s, u_m, C


def oracles_o3_o5() -> tuple[dict, dict]:
    # O3(a): §338(d) n=1, U=(1 2), sigma=1, w=(1,0), R={0}, D={1}
    Vo, Vi = torch.tensor([[1.0]], dtype=torch.float64), torch.tensor([[2.0]], dtype=torch.float64)
    z = torch.zeros_like(Vo)
    bo, bi = block_brackets(Vo, Vo, Vo, z), block_brackets(Vi, Vi, Vi, z)
    ref = math.log(2.5)
    err_338 = max(abs(bi[0] - bo[1] - ref), abs(bi[1] - bo[0] - ref), abs(bi[2] - bo[3] - ref), abs(bi[3] - bo[2] - ref))
    # O3(b): #2499 hand example A=2, v=(1,2), x=(1/4,3/4)
    v, x = (Fraction(1), Fraction(2)), (Fraction(1, 4), Fraction(3, 4))
    r = tuple(vi - 2 * xi for vi, xi in zip(v, x))
    C = [[v[a] * x[b] + x[a] * v[b] - 2 * x[a] * x[b] for b in range(2)] for a in range(2)]
    o3_hand = (r == (Fraction(1, 2), Fraction(1, 2)) and C == [[Fraction(3, 8), Fraction(7, 8)], [Fraction(7, 8), Fraction(15, 8)]])
    o3 = {"pass": err_338 <= 1e-12 and o3_hand, "err_338d": err_338, "hand_2499_exact": o3_hand}
    # O5 (A1): A=diag(2,2,2,2,4), V=[e1,e2,e3,e4+e5], X=[e1/2,e2/2,e3/2,(e4+e5)/3], R=[0,0,0,(e4-e5)/3]
    A_d = [Fraction(2), Fraction(2), Fraction(2), Fraction(2), Fraction(4)]
    V5 = [[Fraction(int(i == j)) for j in range(3)] + [Fraction(int(i >= 3))] for i in range(5)]
    X5 = [[Fraction(int(i == j), 2) for j in range(3)] + [Fraction(int(i >= 3), 3)] for i in range(5)]
    R5 = [[V5[i][j] - A_d[i] * X5[i][j] for j in range(4)] for i in range(5)]
    G5 = [[sum(V5[i][a] * V5[i][b] / A_d[i] for i in range(5)) for b in range(4)] for a in range(4)]
    C5 = [[sum(V5[i][a] * X5[i][b] + X5[i][a] * V5[i][b] - A_d[i] * X5[i][a] * X5[i][b] for i in range(5)) for b in range(4)] for a in range(4)]
    RtR5 = [[sum(R5[i][a] * R5[i][b] for i in range(5)) for b in range(4)] for a in range(4)]
    diag = lambda vals: [[vals[a] if a == b else Fraction(0) for b in range(4)] for a in range(4)]
    ex5 = (G5 == diag([Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(3, 4)])
           and C5 == diag([Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(2, 3)])
           and RtR5 == diag([Fraction(0), Fraction(0), Fraction(0), Fraction(2, 9)]))
    w_struct = math.log(17.0 / 15.0)
    w_scalar = 3.0 * math.log(31.0 / 27.0) + math.log(17.0 / 15.0)
    o5 = {"pass": ex5, "w_struct": w_struct, "w_scalar": w_scalar, "ratio": w_struct / w_scalar}
    return o3, o5


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    make_base = load_make_base()
    o3, o5 = oracles_o3_o5()
    o1_fail, o2_max_err, o4_fail = None, 0.0, None
    sm_wall, sm_cpu, rows = 0.0, 0.0, []
    thrs = {e: e / 8.0 for e in EPS_LIST}
    min_thr = min(thrs.values())

    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2, scale = U.shape[0], U.shape[1], 1.0 / s2, (1.0 / s2) ** 0.5
        k_sel, q_idx = int(w0.sum()), r_list.index(4)
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        U_S = U[:, sel]
        psi_w = float(torch.linalg.slogdet(torch.eye(n, dtype=torch.float64) + inv_s2 * (U_S @ U_S.T)).logabsdet)
        acc = {e: {"t1": [], "t2": [], "t2s": [], "tm": [], "w1": [], "w2": [], "w2s": [], "wm_at_t2": [],
                   "c1": 0, "c2": 0, "c2s": 0, "cm": 0} for e in EPS_LIST}

        for j in range(1, N_SWAPS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            out_i = sel[torch.randperm(k_sel, generator=g)[:4]]
            in_i = unsel[torch.randperm(m - k_sel, generator=g)[:4]]
            w_m = w0.clone(); w_m[out_i] = 0.0
            w_q = w_m.clone(); w_q[in_i] = 1.0
            U_m, U_q = U[:, torch.nonzero(w_m).flatten()], U[:, torch.nonzero(w_q).flatten()]
            truth = float(torch.linalg.slogdet(torch.eye(n, dtype=torch.float64) + inv_s2 * (U_q @ U_q.T)).logabsdet) - psi_w
            V = torch.cat([U[:, in_i], U[:, out_i]], dim=1) * scale
            apply_a = lambda Z, Um=U_m: Z + inv_s2 * (Um @ (Um.T @ Z))

            X, R_cg, P = torch.zeros_like(V), V.clone(), V.clone()
            rr = R_cg.square().sum(dim=0)
            hit = {k: {e: None for e in EPS_LIST} for k in ("t1", "t2", "t2s", "tm")}
            w_at = {k: {e: None for e in EPS_LIST} for k in ("w1", "w2", "w2s", "wm_at_t2")}
            last_w = (float("inf"), float("inf"), float("inf"), float("inf"))

            for t in range(1, MAX_ITER + 1):
                AP = apply_a(P)
                pAp = (P * AP).sum(dim=0)
                alpha = torch.where(pAp > 0.0, rr / pAp.clamp_min(1e-300), 0.0)
                X = X + P * alpha.unsqueeze(0)
                R_cg = R_cg - AP * alpha.unsqueeze(0)
                rr_new = R_cg.square().sum(dim=0)
                beta = torch.where(rr > 0.0, rr_new / rr.clamp_min(1e-300), 0.0)
                P = R_cg + P * beta.unsqueeze(0)
                rr = rr_new

                AX = apply_a(X)
                R = V - AX
                tsw, tsc = time.perf_counter(), time.process_time()
                bi = block_brackets(V[:, :4], X[:, :4], AX[:, :4], R[:, :4])
                bo = block_brackets(V[:, 4:], X[:, 4:], AX[:, 4:], R[:, 4:])
                sm_wall += time.perf_counter() - tsw
                sm_cpu += time.process_time() - tsc

                if j == 1 and t == 3:
                    A_d = torch.eye(n, dtype=torch.float64) + inv_s2 * (U_m @ U_m.T)
                    X_ex, AinvR = torch.linalg.solve(A_d, V), torch.linalg.solve(A_d, R)
                    for sl, blk in ((slice(0, 4), bi), (slice(4, 8), bo)):
                        G_ex = V[:, sl].T @ X_ex[:, sl]
                        err = float((G_ex - blk[6] - R[:, sl].T @ AinvR[:, sl]).abs().max()) / max(1.0, float(G_ex.abs().max()))
                        o2_max_err = max(o2_max_err, err)

                tol = 1e-9 * max(1.0, abs(truth))
                ints = {"first": (bi[0] - bo[1], bi[1] - bo[0]), "sec_f": (bi[2] - bo[3], bi[3] - bo[2]),
                        "sec_s": (bi[2] - bo[4], bi[4] - bo[2])}
                for name, (lo, hi) in ints.items():
                    if (truth < lo - tol or truth > hi + tol) and o1_fail is None:
                        o1_fail = {"base": bname, "j": j, "t": t, "kind": name, "truth": truth, "bracket": [lo, hi]}
                lo_m, hi_m = bi[2] - bo[5], bi[5] - bo[2]
                if o4_fail is None:
                    if truth < lo_m - tol or truth > hi_m + tol:
                        o4_fail = {"base": bname, "j": j, "t": t, "reason": "containment", "truth": truth, "bracket": [lo_m, hi_m]}
                    for blk in (bi, bo):
                        tu = 1e-12 * max(1.0, abs(blk[3]), abs(blk[4]), abs(blk[5]))
                        if blk[5] > blk[4] + tu or blk[4] > blk[3] + tu:
                            o4_fail = {"base": bname, "j": j, "t": t, "reason": "ordering", "u": [blk[5], blk[4], blk[3]]}
                if o1_fail is not None:
                    break

                w1, w2, w2s, wm = ints["first"][1] - ints["first"][0], ints["sec_f"][1] - ints["sec_f"][0], ints["sec_s"][1] - ints["sec_s"][0], hi_m - lo_m
                last_w = (w1, w2, w2s, wm)
                for e, thr in thrs.items():
                    if hit["t1"][e] is None and w1 <= thr: hit["t1"][e], w_at["w1"][e] = t, w1
                    if hit["t2"][e] is None and w2 <= thr: hit["t2"][e], w_at["w2"][e], w_at["wm_at_t2"][e] = t, w2, wm
                    if hit["t2s"][e] is None and w2s <= thr: hit["t2s"][e], w_at["w2s"][e] = t, w2s
                    if hit["tm"][e] is None and wm <= thr: hit["tm"][e] = t
                if w1 <= min_thr and w2 <= min_thr:
                    break

            if o1_fail is not None:
                break
            for e in EPS_LIST:
                st = acc[e]
                for tk, wk, ck, lw in (("t1", "w1", "c1", last_w[0]), ("t2", "w2", "c2", last_w[1]), ("t2s", "w2s", "c2s", last_w[2])):
                    st[tk].append(MAX_ITER if hit[tk][e] is None else hit[tk][e])
                    st[wk].append(lw if w_at[wk][e] is None else w_at[wk][e])
                    st[ck] += int(hit[tk][e] is None)
                st["wm_at_t2"].append(last_w[3] if w_at["wm_at_t2"][e] is None else w_at["wm_at_t2"][e])
                if hit["tm"][e] is None:
                    st["cm"] += 1
                else:
                    st["tm"].append(hit["tm"][e])

        if o1_fail is not None:
            break
        for e in EPS_LIST:
            st = acc[e]
            mv1, mv2, mv2s = 16 * sum(st["t1"]), 16 * sum(st["t2"]), 16 * sum(st["t2s"])
            mvm = 16 * sum(st["tm"]) if st["cm"] == 0 else None
            rows.append({
                "base": bname, "eps": e, "t1_med": statistics.median(st["t1"]), "t1_max": max(st["t1"]),
                "t2_med": statistics.median(st["t2"]), "t2_max": max(st["t2"]),
                "t2s_med": statistics.median(st["t2s"]), "t2s_max": max(st["t2s"]),
                "tm_med": statistics.median(st["tm"]) if st["tm"] else None, "tm_censored": st["cm"],
                "mv1": mv1, "mv2": mv2, "mv2s": mv2s, "mvm": mvm, "ratio_mv1_mv2": mv1 / mv2,
                "ratio_mv1_mv2s": mv1 / mv2s, "w1_med": statistics.median(st["w1"]), "w2_med": statistics.median(st["w2"]),
                "w2s_med": statistics.median(st["w2s"]), "wm_at_t2_med": statistics.median(st["wm_at_t2"]),
                "cap1": st["c1"], "cap2": st["c2"], "cap2s": st["c2s"],
            })
            print(f"{bname} eps={e}: t1_med={rows[-1]['t1_med']:.1f} t2_med={rows[-1]['t2_med']:.1f} "
                  f"mv1/mv2={rows[-1]['ratio_mv1_mv2']:.3f} cap1={st['c1']} cap2={st['c2']} tm_cens={st['cm']}", flush=True)

    o_ok = (o1_fail is None) and (o2_max_err <= 1e-9) and o3["pass"]
    go = o_ok and all(r["ratio_mv1_mv2"] >= 2.0 for r in rows if r["base"] in ("L1", "L2"))
    decision = "FAIL" if not o_ok else ("SECOND-ORDER-GO" if go else "NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4), "small_matrix_wall_sec": round(sm_wall, 4),
        "small_matrix_cpu_sec": round(sm_cpu, 4), "seeds": "100000 + 10000*f + 1000*q + j (r=4, j=1..49)",
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2_max_err <= 1e-9, "O2_max_rel_err": o2_max_err,
                    "O3": o3, "O4_diag": o4_fail is None, "O4_fail": o4_fail, "O5_diag": o5},
        "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_fail is None} O2={o2_max_err:.2e} O3={o3['pass']} O4={o4_fail is None} "
          f"O5={o5['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s sm_wall={out['small_matrix_wall_sec']}s")


if __name__ == "__main__":
    main()
