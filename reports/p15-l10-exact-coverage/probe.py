"""P15 / L10 probe: §354 exact integer coverage decision vs float64 staircase (#2605, A1, O2 ruling)."""
from __future__ import annotations

import importlib.util, json, platform, statistics, subprocess, time
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import torch

ROOT = Path(__file__).resolve().parents[2]
mp.mp.dps, mp.iv.dps = 60, 100


def load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def det_tradj(V: list[list[int]], c: tuple[int, ...], p: int) -> tuple[int, int]:
    S = [[sum(c[i] * V[i][a] * V[i][b] for i in range(len(c))) for b in range(p)] for a in range(p)]
    if p == 2:
        return S[0][0] * S[1][1] - S[0][1] ** 2, S[0][0] + S[1][1]
    m00, m11, m22 = S[1][1] * S[2][2] - S[1][2] ** 2, S[0][0] * S[2][2] - S[0][2] ** 2, S[0][0] * S[1][1] - S[0][1] ** 2
    D = S[0][0] * m00 - S[0][1] * (S[0][1] * S[2][2] - S[1][2] * S[0][2]) + S[0][2] * (S[0][1] * S[1][2] - S[1][1] * S[0][2])
    return D, m00 + m11 + m22

def enum_exact(V: list[list[int]], n: int, L: int, comp_fn):
    m, p = len(V), len(V[0])
    comps, Ds, Hs = [], [], []
    for c in comp_fn(m, n):
        D, H = det_tradj(V, c, p)
        if D > 0:
            comps.append(c); Ds.append(D); Hs.append(H)
    F_r, ws = torch.tensor(V, dtype=torch.float64) / float(L), torch.tensor(comps, dtype=torch.float64) / float(n)
    M = torch.einsum("bm,mp,mq->bpq", ws, F_r, F_r)
    M = 0.5 * (M + M.transpose(-1, -2))
    xf = torch.linalg.slogdet(M).logabsdet / float(p)
    yf = -torch.linalg.inv(M).diagonal(dim1=-2, dim2=-1).sum(-1).log()
    return comps, Ds, Hs, M, torch.stack([xf, yf], dim=1)

def cmp_ratio(Q: Fraction, T0: Fraction, a: int, b: int, iv_aT0) -> int | None:
    if b == 1:
        T = Fraction(1) if a == 0 else T0
        return (Q > T) - (Q < T)
    if b == 100:
        lhs, rhs = (Q.numerator ** 100) * T0.denominator, T0.numerator * (Q.denominator ** 100)
        return (lhs > rhs) - (lhs < rhs)
    if (Q <= 1 and T0 > 1 and a > 0) or (Q < 1 and T0 >= 1 and a >= 0):
        return -1
    if Q == T0 and T0 > 1:
        return (b > a) - (b < a)
    for dps in (100, 200):
        mp.iv.dps = dps
        rhs = iv_aT0 if dps == 100 else a * (mp.iv.log(mp.iv.mpf(T0.numerator)) - mp.iv.log(mp.iv.mpf(T0.denominator)))
        d = b * (mp.iv.log(mp.iv.mpf(Q.numerator)) - mp.iv.log(mp.iv.mpf(Q.denominator))) - rhs
        if d.a > 0: mp.iv.dps = 100; return 1
        if d.b < 0: mp.iv.dps = 100; return -1
    mp.iv.dps = 100; return None

def exact_staircase(As: list[int], Bs: list[Fraction], R_idx: list[int], T0: Fraction, a: int, b: int):
    by_a: dict[int, Fraction] = {}
    for r in R_idx:
        by_a[As[r]] = max(by_a.get(As[r], Fraction(0)), Bs[r])
    sa = sorted(by_a); sb = [by_a[k] for k in sa]
    for i in range(len(sb) - 2, -1, -1): sb[i] = max(sb[i], sb[i + 1])
    K = len(sa)
    iv_aT0 = None if b in (1, 100) else a * (mp.iv.log(mp.iv.mpf(T0.numerator)) - mp.iv.log(mp.iv.mpf(T0.denominator)))
    iv_log_a = {v: mp.iv.log(mp.iv.mpf(v)) for v in set(As)} if b not in (1, 100) else None
    eq_cnt, unk_cnt, ok = 0, 0, True

    def cmp_a(Az: int, Ai: int) -> int | None:
        if iv_log_a is not None and Az != Ai:
            d = b * (iv_log_a[Az] - iv_log_a[Ai]) - iv_aT0
            if d.a > 0: return 1
            if d.b < 0: return -1
        return cmp_ratio(Fraction(Az, Ai), T0, a, b, iv_aT0)

    def check_b(ratio: Fraction):
        nonlocal eq_cnt, unk_cnt, ok
        c = cmp_ratio(ratio, T0, a, b, iv_aT0)
        if c is None: unk_cnt += 1
        else:
            eq_cnt += int(c == 0)
            if c > 0: ok = False

    check_b(max(Bs) / sb[0])
    for i, ai in enumerate(sa):
        above_b: list[Fraction] = []
        for Az, Bz in zip(As, Bs):
            ca = cmp_a(Az, ai)
            if ca is None: unk_cnt += 1
            elif ca == 0: eq_cnt += 1
            elif ca > 0: above_b.append(Bz)
        if i == K - 1:
            if above_b: ok = False
        elif above_b:
            check_b(max(above_b) / sb[i + 1])
    return (None if unk_cnt > 0 else ok), K + 1, eq_cnt, unk_cnt

def float_staircase(xf: list[float], yf: list[float], R_idx: list[int], delta_f: float) -> bool:
    by_a: dict[float, float] = {}
    for r in R_idx:
        a, b = xf[r] + delta_f, yf[r] + delta_f
        by_a[a] = max(by_a.get(a, -float("inf")), b)
    sa = sorted(by_a); sb = [by_a[k] for k in sa]
    for i in range(len(sb) - 2, -1, -1): sb[i] = max(sb[i], sb[i + 1])
    if max(yf) > sb[0]: return False
    for i, ai in enumerate(sa):
        ab = [y for x, y in zip(xf, yf) if x > ai]
        if (i == len(sa) - 1 and ab) or (i < len(sa) - 1 and ab and max(ab) > sb[i + 1]): return False
    return True

def run_o1_o4(comp_fn) -> tuple[dict, dict]:
    _, Ds, Hs, _, _ = enum_exact([[1, 0], [0, 1], [1, 1]], 2, 1, comp_fn)
    Bs, r0 = [Fraction(D, H) ** 2 for D, H in zip(Ds, Hs)], Hs.index(3)
    T_C = max(max(Fraction(1), Fraction(D, Ds[r0]), B / Bs[r0]) for D, B in zip(Ds, Bs))
    c_norm = float((mp.log(T_C.numerator) - mp.log(T_C.denominator)) / 2)
    c_raw = max(Fraction(2 * Hs[r0], Ds[r0]) - Fraction(2 * H, D) for D, H in zip(Ds, Hs))
    o1_err = abs(c_norm - float(mp.log(mp.mpf(3) / 2)))
    o1 = {"pass": c_raw == 2 and o1_err <= 1e-15, "raw_cov": str(c_raw), "norm_cov": c_norm, "err": o1_err}
    mp.mp.dps = 60; a60 = mp.log(1) / 3 - mp.log(30000); thr60 = (mp.mpf(30000) ** 3) * mp.exp(3 * a60)
    naive_gt = bool(mp.mpf(1) > thr60)
    res_rat, _, eq_rat, unk_rat = exact_staircase([1], [Fraction(1, 27)], [0], Fraction(1), 0, 1)
    o4 = {"pass": naive_gt and res_rat is True and eq_rat >= 1 and unk_rat == 0, "naive_60dps_diff": float(thr60 - 1),
          "naive_gt_wrong": naive_gt, "rational_yes": res_rat, "rational_eq_cnt": eq_rat, "rational_unk_cnt": unk_rat}
    return o1, o4

def check_o2(V, comps, Ds, Hs, M_f, n: int, L: int, p: int):
    dets_f, trs_f = torch.linalg.det(M_f).tolist(), torch.linalg.inv(M_f).diagonal(dim1=-2, dim2=-1).sum(-1).tolist()
    conds_f = torch.linalg.cond(M_f).tolist()
    F_mp = [[mp.mpf(x) / L for x in row] for row in V]
    mp_err, f64_err, max_cond, max_ratio, f64_ok, sc = mp.mpf(0), 0.0, 0.0, 0.0, True, mp.mpf((n * L * L) ** p)
    for c, D, H, df, tf, k2 in zip(comps, Ds, Hs, dets_f, trs_f, conds_f):
        M_mp = mp.matrix([[sum(mp.mpf(c[i]) * F_mp[i][a] * F_mp[i][b] for i in range(len(c))) / n for b in range(p)] for a in range(p)])
        det_ex, tr_ex = mp.mpf(D) / sc, mp.mpf(n * L * L * H) / mp.mpf(D)
        det_mp, inv_mp = mp.det(M_mp), M_mp ** -1
        tr_mp = sum(inv_mp[a, a] for a in range(p))
        mp_err = max(mp_err, abs(det_mp - det_ex) / det_ex, abs(tr_mp - tr_ex) / tr_ex)
        rf = float(max(abs(mp.mpf(df) - det_ex) / det_ex, abs(mp.mpf(tf) - tr_ex) / tr_ex))
        f64_err, max_cond, max_ratio = max(f64_err, rf), max(max_cond, k2), max(max_ratio, rf / k2)
        if rf > 1e-14 * k2: f64_ok = False
    return float(mp_err), f64_err, max_cond, max_ratio, f64_ok

def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2526, p2544 = load_mod("p2526", "reports/p15-l10-local-exchange/probe.py"), load_mod("p2544", "reports/p15-l10-sandwich-weights/probe.py")
    cs = json.loads((ROOT / "reports/p15-l10-certified-sandwich/results.json").read_text(encoding="utf-8"))
    o1, o4 = run_o1_o4(p2526.compositions)
    o2_mp, o2_f64, o2_cond, o2_rat, o2_f64_ok, o3_ok, dom_env = 0.0, 0.0, 0.0, 0.0, True, True, 0
    tot_pairs = tot_eb_mis = tot_fl_mis = tot_eq = tot_unk = 0
    fl_mismatches, per_inst, by_grp = [], [], {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}
    for k_idx, item in enumerate(cs["per_instance"]):
        fam, idx, n = item["family"], item["idx"], item["n"]
        F = torch.randn(6, 3, generator=torch.Generator().manual_seed((7100 if fam == "F2" else 7200) + idx), dtype=torch.float64)
        V = [[round(100.0 * float(v)) for v in row] for row in F.tolist()]
        F_int, L, p = max(abs(x) for row in V for x in row), 100, 3
        comps, Ds, Hs, M_f, objs_f = enum_exact(V, n, L, p2526.compositions)
        if k_idx < 5:
            me, fe, kc, kr, fok = check_o2(V, comps, Ds, Hs, M_f, n, L, p)
            o2_mp, o2_f64, o2_cond, o2_rat, o2_f64_ok = max(o2_mp, me), max(o2_f64, fe), max(o2_cond, kc), max(o2_rat, kr), o2_f64_ok and fok
        Bs = [Fraction(D, H) ** p for D, H in zip(Ds, Hs)]
        R_idx = [e[2] for e in p2544.extreme_envelope(objs_f, p2526)[0]]
        dom_r = sum(any(Ds[z] >= Ds[r] and Bs[z] >= Bs[r] and (Ds[z], Bs[z]) != (Ds[r], Bs[r]) for z in range(len(Ds))) for r in R_idx)
        dom_env += dom_r
        T_C = max(min(max(Fraction(1), Fraction(Ds[z], Ds[r]), Bs[z] / Bs[r]) for r in R_idx) for z in range(len(Ds)))
        C_mp, T_Lx = (mp.log(T_C.numerator) - mp.log(T_C.denominator)) / p, Fraction(max(Ds), min(Ds))
        Lx_mp = (mp.log(T_Lx.numerator) - mp.log(T_Lx.denominator)) / p
        tests = [("0", Fraction(1), 0, 1, mp.mpf(0))]
        if T_C > 1:
            tests += [("C", T_C, 1, 1, C_mp), ("C_minus", T_C, 999999, 1000000, C_mp * mp.mpf("0.999999")), ("C_plus", T_C, 1000001, 1000000, C_mp * mp.mpf("1.000001"))]
        if T_Lx > 1 and (T_C.numerator ** 100) * T_Lx.denominator != T_Lx.numerator * (T_C.denominator ** 100):
            tests.append(("0.01_Lx", T_Lx, 1, 100, mp.mpf("0.01") * Lx_mp))
        xf, yf, log_nL2 = objs_f[:, 0].tolist(), objs_f[:, 1].tolist(), mp.log(n * L * L)
        x_mp, y_mp = [mp.log(D) / p - log_nL2 for D in Ds], [mp.log(D) - mp.log(H) - log_nL2 for D, H in zip(Ds, Hs)]
        err_x, err_y = max(abs(mp.mpf(x) - xm) for x, xm in zip(xf, x_mp)), max(abs(mp.mpf(y) - ym) for y, ym in zip(yf, y_mp))
        uD, uR = sorted(set(Ds)), sorted(set(Fraction(D, H) for D, H in zip(Ds, Hs)))
        gap_x = min((mp.log(b) - mp.log(a)) / p for a, b in zip(uD, uD[1:])) if len(uD) > 1 else mp.inf
        gap_y = min(mp.log(b.numerator * a.denominator) - mp.log(a.numerator * b.denominator) for a, b in zip(uR, uR[1:])) if len(uR) > 1 else mp.inf
        B_b = n * F_int * F_int; N_b, J_b = B_b ** p, p * (B_b ** (p - 1))
        g1, g2 = float(mp.log1p(mp.mpf(1) / N_b) / p), float(mp.log1p(mp.mpf(1) / (J_b * N_b)))
        inst_eq = inst_unk = q_k1 = 0; by_d = {}
        for lbl, T0, a_e, b_e, d_mp in tests:
            tot_pairs += 1
            b_res = (T_C <= (Fraction(1) if a_e == 0 else T0)) if b_e == 1 else (((T_C.numerator ** 100) * T0.denominator <= T0.numerator * (T_C.denominator ** 100)) if b_e == 100 else (a_e > b_e))
            e_res, q_k1, eq_c, unk_c = exact_staircase(Ds, Bs, R_idx, T0, a_e, b_e)
            fl_res = float_staircase(xf, yf, R_idx, float(d_mp))
            by_d[lbl] = {"E": e_res, "B": b_res, "Fl": fl_res, "eq": eq_c, "unk": unk_c}
            inst_eq += eq_c; inst_unk += unk_c; tot_eq += eq_c; tot_unk += unk_c
            if e_res is not None and e_res != b_res: tot_eb_mis += 1
            if e_res is not None and fl_res != e_res:
                tot_fl_mis += 1; df = float(d_mp)
                ex_m = [min(max(x_mp[z] - x_mp[r], y_mp[z] - y_mp[r], mp.mpf(0)) for r in R_idx) - d_mp for z in range(len(Ds))]
                fl_m = [min(max(xf[z] - xf[r], yf[z] - yf[r], 0.0) for r in R_idx) - df for z in range(len(Ds))]
                oz = max(range(len(Ds)), key=lambda z: fl_m[z] if not fl_res else float(ex_m[z]))
                fl_mismatches.append({"family": fam, "idx": idx, "n": n, "delta_lbl": lbl, "delta": df, "E": e_res, "Fl": fl_res, "z": oz, "exact_margin": float(ex_m[oz]), "float_margin": fl_m[oz]})
            if (lbl == "C" and e_res is not True) or (lbl == "C_minus" and e_res is not False): o3_ok = False
        if T_C == 1 and exact_staircase(Ds, Bs, R_idx, Fraction(1), 0, 1)[0] is not True: o3_ok = False
        q_cert = item["S"]["Q_cert"]["0.0001"]
        rec = {"family": fam, "idx": idx, "n": n, "F_int": F_int, "Z_n": len(Ds), "K_plus_1": q_k1, "Q_cert_1e4": q_cert, "total_cert": q_cert + q_k1, "C_R": float(C_mp), "dom_env": dom_r,
               "min_gap_x": float(gap_x), "min_gap_y": float(gap_y), "g1": g1, "g2": g2, "max_err_x": float(err_x), "max_err_y": float(err_y), "safe_margin": bool(err_x < gap_x / 2 and err_y < gap_y / 2), "eq_cnt": inst_eq, "unk_cnt": inst_unk, "by_delta": by_d}
        per_inst.append(rec); by_grp[f"{fam}_n{n}"].append(rec)
    o2 = {"pass": o2_mp <= 1e-50 and o2_f64_ok, "mp60_pass": o2_mp <= 1e-50, "mp60_max_rel_err": o2_mp, "f64_pass": o2_f64_ok, "f64_max_rel_err": o2_f64, "max_cond2": o2_cond, "max_rel_over_cond2": o2_rat}
    dec = "EXACT-GO" if (tot_eb_mis == 0 and tot_unk == 0 and o1["pass"] and o2["pass"] and o3_ok and o4["pass"]) else ("EXACT-PARTIAL" if (tot_eb_mis == 0 and tot_unk > 0) else "EXACT-FAIL")
    sec = "FLOAT-MISMATCH" if tot_fl_mis > 0 else ("FLOAT-OBSERVED-SAFE" if all(r["safe_margin"] for r in per_inst) else "FLOAT-UNCERTIFIED")
    summ = lambda rs: {"count": len(rs), "med_Z_n": statistics.median(r["Z_n"] for r in rs), "med_K_plus_1": statistics.median(r["K_plus_1"] for r in rs), "med_Q_cert_1e4": statistics.median(r["Q_cert_1e4"] for r in rs), "med_total_cert": statistics.median(r["total_cert"] for r in rs), "min_gap_x": min(r["min_gap_x"] for r in rs), "min_gap_y": min(r["min_gap_y"] for r in rs), "max_err_x": max(r["max_err_x"] for r in rs), "max_err_y": max(r["max_err_y"] for r in rs), "min_g1": min(r["g1"] for r in rs), "min_g2": min(r["g2"] for r in rs)}
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {"git_sha": sha, "host": {"os": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(), "torch": torch.__version__, "mpmath": mp.__version__},
           "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4), "seeds": {"F2": "7100..7149", "F4": "7200..7249", "L": 100},
           "oracles": {"O1": o1, "O2": o2, "O3": {"pass": o3_ok}, "O4": o4}, "totals": {"pairs": tot_pairs, "eb_mismatches": tot_eb_mis, "fl_mismatches": tot_fl_mis, "eq_cnt": tot_eq, "unk_cnt": tot_unk, "dom_env": dom_env},
           "decision": dec, "secondary": sec, "fl_mismatches": fl_mismatches, "combined": summ(per_inst), "by_group": {k: summ(v) for k, v in by_grp.items()}, "per_instance": per_inst}
    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": dec, "secondary": sec, "oracles": out["oracles"], "totals": out["totals"], "wall_sec": out["wall_sec"], "cpu_sec": out["cpu_sec"]}, indent=2))

if __name__ == "__main__":
    main()
