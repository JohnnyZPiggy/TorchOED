"""P13/L08 probe: exact §342(c) switch radii and disagreement measure vs #2522 51-point grid (#2546, A2, A3)."""
from __future__ import annotations
import importlib.util, itertools, json, math, platform, random, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np, scipy, torch
ROOT = Path(__file__).resolve().parents[2]
_sp = importlib.util.spec_from_file_location("ms_probe", ROOT / "reports/p13-l08-multistate-rankings/probe.py")
_ms = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_ms)
F0, F1, TOL, RADII_F = Fraction(0), Fraction(1), Fraction(1, 10**9), [Fraction(j, 50) for j in range(51)]
def rand_lik_f(rng: random.Random, K: int, Y: int):
    rows = []
    for _ in range(K):
        while (s := sum(r := [rng.randint(0, 9) for _ in range(Y)])) == 0: pass
        rows.append([Fraction(x, s) for x in r])
    return rows
def rand_instance_f(seed: int, K: int = 3):
    rng = random.Random(seed)
    L = [[F0 if a == k else Fraction(rng.randint(1, 9)) for k in range(K)] for a in range(K)]
    pr = [rng.randint(1, 9) for _ in range(K)]
    p = [Fraction(x, sum(pr)) for x in pr]
    return L, p, rand_lik_f(rng, K, rng.choice((1, 2, 3))), rand_lik_f(rng, K, rng.choice((1, 2, 3))), Fraction(rng.randint(0, 10), 100), Fraction(rng.randint(0, 10), 100)
def nondom(L, P):
    K, Y = len(P), len(P[0])
    raw = [tuple(sum(L[a][k] * P[k][y] for y, a in enumerate(rho)) for k in range(K)) for rho in itertools.product(range(K), repeat=Y)]
    u = list(dict.fromkeys(raw))
    nd = [v for i, v in enumerate(u) if not any(i != j and all(w[k] <= v[k] for k in range(K)) for j, w in enumerate(u))]
    return nd, len(raw) - len(nd)
def _irow(cs, b, q):
    d = math.lcm(*(x.denominator for x in (*cs, b, q)))
    return tuple(int(x * d) for x in (*cs, b, q))
def pw_env(pieces, lo0, hi0):
    pts = {lo0, hi0} | {x for lo, hi, _, _ in pieces for x in (lo, hi)}
    for (a1, b1, m1, c1), (a2, b2, m2, c2) in itertools.combinations(pieces, 2):
        if m1 != m2 and max(a1, a2) < (x := (c2 - c1) / (m1 - m2)) < min(b1, b2): pts.add(x)
    ev, out = sorted(pts), []
    for a, b in zip(ev[:-1], ev[1:]):
        mid = (a + b) / 2
        _, m, c = max(((m * mid + c, m, c) for lo, hi, m, c in pieces if lo <= a and b <= hi), key=lambda z: z[0])
        if out and out[-1][2] == m and out[-1][3] == c: out[-1] = (out[-1][0], b, m, c)
        else: out.append((a, b, m, c))
    return out
def solve_lp(K: int, p, vecs, c0: Fraction, R: Fraction):
    rows = [_irow([-F1 if i == k else F0 for i in range(K - 1)] + [F0], F0, F0) for k in range(K - 1)]
    rows.append(_irow([F1] * (K - 1) + [F0], F1, F0))
    for sz in range(1, K):
        for S in itertools.combinations(range(K), sz):
            if K - 1 not in S: rows.append(_irow([F1 if i in S else F0 for i in range(K - 1)] + [F0], sum(p[i] for i in S), F1))
            else:
                T = [i for i in range(K - 1) if i not in S]
                rows.append(_irow([-F1 if i in T else F0 for i in range(K - 1)] + [F0], -sum(p[i] for i in T), F1))
    n_geo = len(rows)
    rows.extend(_irow([-(a[i] - a[K - 1]) for i in range(K - 1)] + [F1], a[K - 1] + c0, F0) for a in vecs)
    Rn, Rd, cands, n_tot = R.numerator, R.denominator, {}, len(rows)
    for comb in itertools.combinations(range(n_tot), K):
        if comb[-1] < n_geo: continue
        if K == 2:
            r0, r1 = rows[comb[0]], rows[comb[1]]; D = r0[0] * r1[1] - r0[1] * r1[0]
            if D == 0: continue
            u, v = [r1[1] * r0[2] - r0[1] * r1[2], r0[0] * r1[2] - r1[0] * r0[2]], [r1[1] * r0[3] - r0[1] * r1[3], r0[0] * r1[3] - r1[0] * r0[3]]
        else:
            (a00, a01, a02, b0, q0), (a10, a11, a12, b1, q1), (a20, a21, a22, b2, q2) = rows[comb[0]], rows[comb[1]], rows[comb[2]]
            c00, c01, c02 = a11 * a22 - a12 * a21, a12 * a20 - a10 * a22, a10 * a21 - a11 * a20
            D = a00 * c00 + a01 * c01 + a02 * c02
            if D == 0: continue
            c10, c11, c12 = a02 * a21 - a01 * a22, a00 * a22 - a02 * a20, a01 * a20 - a00 * a21
            c20, c21, c22 = a01 * a12 - a02 * a11, a02 * a10 - a00 * a12, a00 * a11 - a01 * a10
            u = [c00 * b0 + c10 * b1 + c20 * b2, c01 * b0 + c11 * b1 + c21 * b2, c02 * b0 + c12 * b1 + c22 * b2]
            v = [c00 * q0 + c10 * q1 + c20 * q2, c01 * q0 + c11 * q1 + c21 * q2, c02 * q0 + c12 * q1 + c22 * q2]
        if D < 0: D, u, v = -D, [-x for x in u], [-x for x in v]
        ln, ld, hn, hd, ok = 0, 1, Rn, Rd, True
        for m in range(n_tot):
            if m in comb: continue
            rm = rows[m]
            l0, l1 = sum(rm[i] * u[i] for i in range(K)), sum(rm[i] * v[i] for i in range(K))
            Am, Bm = l1 - D * rm[K + 1], D * rm[K] - l0
            if Am == 0:
                if Bm < 0: ok = False; break
            elif Am > 0:
                if Bm * hd < hn * Am: hn, hd = Bm, Am
            elif (-Bm) * ld > ln * (-Am): ln, ld = -Bm, -Am
            if ln * hd > hn * ld: ok = False; break
        if ok:
            lo, hi, key = Fraction(ln, ld), Fraction(hn, hd), (Fraction(v[K - 1], D), Fraction(u[K - 1], D))
            cands[key] = (min(cands[key][0], lo), max(cands[key][1], hi)) if key in cands else (lo, hi)
    return pw_env([(lo, hi, m, b) for (m, b), (lo, hi) in cands.items()], F0, R)
def pw_eval(pw, x: Fraction) -> Fraction:
    return next(m * x + b for lo, hi, m, b in pw if lo <= x <= hi)
def pw_sub(p1, p2):
    ev, out = sorted({x for p in (p1, p2) for lo, hi, _, _ in p for x in (lo, hi)}), []
    for a, b in zip(ev[:-1], ev[1:]):
        mid = (a + b) / 2
        _, _, m1, b1 = next(z for z in p1 if z[0] <= mid <= z[1]); _, _, m2, b2 = next(z for z in p2 if z[0] <= mid <= z[1])
        m, c = m1 - m2, b1 - b2
        if out and out[-1][2] == m and out[-1][3] == c: out[-1] = (out[-1][0], b, m, c)
        else: out.append((a, b, m, c))
    return out
def reversals(M_pw):
    sg = lambda x: 1 if x > 0 else (-1 if x < 0 else 0)
    seq = [sg(M_pw[0][2] * M_pw[0][0] + M_pw[0][3])]
    for lo, hi, m, b in M_pw:
        if m != 0 and lo < (r := -b / m) < hi: seq.extend((sg(m * lo + b), 0, sg(m * hi + b)))
        else: seq.append(sg(m * ((lo + hi) / 2) + b))
        seq.append(sg(m * hi + b))
    nz = [s for s in seq if s != 0]
    return sum(1 for a, b in zip(nz[:-1], nz[1:]) if a != b)
def measure(M_pw, W_pw, thr: Fraction, b_lo: Fraction, b_hi: Fraction) -> Fraction:
    ev = sorted({b_lo, b_hi} | {x for p in (M_pw, W_pw) for lo, hi, _, _ in p for x in (lo, hi) if b_lo < x < b_hi})
    tot = F0
    for a, b in zip(ev[:-1], ev[1:]):
        mid = (a + b) / 2
        _, _, mM, bM = next(z for z in M_pw if z[0] <= mid <= z[1]); _, _, mW, bW = next(z for z in W_pw if z[0] <= mid <= z[1])
        lo, hi = a, b
        for sl, ic, rhs in ((mM, bM, -thr), (-mW, -bW, -thr)):
            if sl == 0:
                if not (ic < rhs): lo = hi; break
            elif sl > 0: hi = min(hi, (rhs - ic) / sl)
            else: lo = max(lo, (rhs - ic) / sl)
        if hi > lo: tot += hi - lo
    return tot
def main():
    t0, c0 = time.perf_counter(), time.process_time()
    L0, p0 = [[F0, F1], [F1, F0]], [Fraction(1, 2), Fraction(1, 2)]
    d0, _ = nondom(L0, [[F1, F0], [F0, F1]]); e0, _ = nondom(L0, [[F1], [F1]])
    Vd0, Ve0 = solve_lp(2, p0, d0, Fraction(1, 4), Fraction(1, 2)), solve_lp(2, p0, e0, F0, Fraction(1, 2))
    W0 = pw_env([z for ae in e0 for z in solve_lp(2, p0, [tuple(ad[k] - ae[k] for k in range(2)) for ad in d0], Fraction(1, 4), Fraction(1, 2))], F0, Fraction(1, 2))
    o1 = (Vd0 == [(F0, Fraction(1, 2), F0, Fraction(1, 4))] and Ve0 == [(F0, Fraction(1, 2), F0, Fraction(1, 2))]
          and W0 == [(F0, Fraction(1, 2), F1, Fraction(-1, 4))] and measure(pw_sub(Vd0, Ve0), W0, F0, F0, Fraction(1, 2)) == Fraction(1, 4))
    nup = pb = pa = nul = dd_t = de_t = s344 = tot_ex = tot_gr = tot_miss = 0
    lift_ok, o3_ok, s34402, o2_err, ex_h, gr_h = True, True, None, 0.0, {}, {}
    bmc, bzc, bgf, bgr, adj, gen, rng_o2 = [F0] * 10, [F0] * 10, [[0, 0, 0] for _ in range(10)], [[0, 0, 0] for _ in range(10)], [], [], random.Random(2546)
    for i in range(150):
        seed = 34400 + i
        L, p, P1, P2, c1, c2 = rand_instance_f(seed, 3)
        Lf, pf, P1f, P2f, c1f, c2f = _ms.rand_instance(random.Random(seed), 3)
        lift_ok &= (sum(p) == F1 and all(x >= 0 for x in p) and all(sum(r) == F1 for r in P1 + P2)
                    and all(float(L[a][k]) == float(Lf[a, k]) for a in range(3) for k in range(3)) and all(float(p[k]) == float(pf[k]) for k in range(3))
                    and all(float(P1[k][y]) == float(P1f[k, y]) for k in range(3) for y in range(len(P1[0])))
                    and all(float(P2[k][y]) == float(P2f[k, y]) for k in range(3) for y in range(len(P2[0]))) and float(c1) == c1f and float(c2) == c2f)
        sp = sum(Fraction(float(x)) for x in pf)
        if sp != F1: nup += 1; pb += int(sp < F1); pa += int(sp > F1)
        if seed == 34402: s34402 = str(F1 - sp)
        nul += sum(1 for P in (P1f, P2f) for row in P if sum(Fraction(float(x)) for x in row) != F1)
        R = max(F1 - pk for pk in p)
        nd_d, dd = nondom(L, P1); nd_e, de = nondom(L, P2); dd_t += dd; de_t += de
        Vd, Ve = solve_lp(3, p, nd_d, c1, R), solve_lp(3, p, nd_e, c2, R)
        W = pw_env([z for ae in nd_e for z in solve_lp(3, p, [tuple(ad[k] - ae[k] for k in range(3)) for ad in nd_d], c1 - c2, R)], F0, R)
        M, ex_rev = pw_sub(Vd, Ve), reversals(pw_sub(Vd, Ve))
        Jd, Je = math.comb(12 + 3**len(P1[0]), 3), math.comb(12 + 3**len(P2[0]), 3)
        for Vp in (Vd, Ve):
            sl = [m for _, _, m, _ in Vp]
            if any(s < 0 for s in sl) or any(a < b for a, b in zip(sl[:-1], sl[1:])): o3_ok = False
        if len(Vd) > Jd or len(Ve) > Je or len(M) > Jd + Je - 1 or ex_rev > Jd + Je - 1 or pw_eval(M, F0) != pw_eval(W, F0) or any(pw_eval(W, x) < pw_eval(M, x) for lo, hi, _, _ in M + W for x in (lo, hi)):
            o3_ok = False
        W_rev_R = max(pw_eval(solve_lp(3, p, [tuple(ae[k] - ad[k] for k in range(3)) for ae in nd_e], F0, R), R) for ad in nd_d)
        if pw_eval(W, R) < F0 or (c1 - c2) > W_rev_R: s344 += 51
        ext = lambda pw: pw if R >= F1 else pw + [(R, F1, F0, pw_eval(pw, R))]
        M_x, W_x = ext(M), ext(W)
        if i < 20:
            o2_r = [Fraction(rng_o2.randint(0, 1000), 1000) * R for _ in range(25)]
            r_lp, _, _ = _ms.solve_instance_radii(np.array([[float(x) for x in r] for r in L]), np.array([float(x) for x in p]), np.array([[float(x) for x in r] for r in P1]), np.array([[float(x) for x in r] for r in P2]), float(c1), float(c2), [float(x) for x in o2_r])
            for rr, (v1l, v2l, _, wl, _) in zip(o2_r, r_lp):
                for ev_v, lp_v in ((float(pw_eval(Vd, rr) - c1), v1l), (float(pw_eval(Ve, rr) - c2), v2l), (float(pw_eval(W, rr)), wl)):
                    o2_err = max(o2_err, abs(ev_v - lp_v) / max(1.0, abs(ev_v)))
        r_flt, _, _ = _ms.solve_instance_radii(Lf, pf, P1f, P2f, c1f, c2f, _ms.RADII)
        gM = []
        for j, (_, _, mf, wf, _) in enumerate(r_flt):
            bi = min(9, j // 5); mr, wr = pw_eval(M_x, RADII_F[j]), pw_eval(W_x, RADII_F[j])
            sMf, sWf = _ms.sgn(mf), _ms.sgn(wf)
            sMr, sWr = (1 if mr > TOL else (-1 if mr < -TOL else 0)), (1 if wr > TOL else (-1 if wr < -TOL else 0))
            gM.append(1 if mr > 0 else (-1 if mr < 0 else 0))
            bgf[bi][0] += 1; bgr[bi][0] += 1
            if sMf == 0 or sWf == 0: bgf[bi][2] += 1
            elif sMf != sWf: bgf[bi][1] += 1
            if sMr == 0 or sWr == 0: bgr[bi][2] += 1
            elif sMr != sWr: bgr[bi][1] += 1
            if (sMf, sWf) != (sMr, sWr):
                (adj if (abs(abs(mr) - TOL) <= TOL or abs(abs(wr) - TOL) <= TOL) else gen).append({"seed": seed, "j": j, "M_rat": str(mr), "W_rat": str(wr), "M_flt": mf, "W_flt": wf})
        nz_g = [s for s in gM if s != 0]; gr_rev = sum(1 for a, b in zip(nz_g[:-1], nz_g[1:]) if a != b)
        tot_ex += ex_rev; tot_gr += gr_rev; tot_miss += max(0, ex_rev - gr_rev)
        ex_h[str(ex_rev)] = ex_h.get(str(ex_rev), 0) + 1; gr_h[str(gr_rev)] = gr_h.get(str(gr_rev), 0) + 1
        for bi in range(10):
            blo, bhi = Fraction(bi, 10), Fraction(bi + 1, 10)
            bmc[bi] += measure(M_x, W_x, TOL, blo, bhi); bzc[bi] += measure(M_x, W_x, F0, blo, bhi)
    top_cont, miss_f = float(bmc[9] / 15), (tot_miss / tot_ex if tot_ex else 0.0)
    dec = "GRID-ADEQUATE" if (miss_f <= 0.01 and abs(top_cont - 0.40) <= 0.01) else "GRID-BIASED"
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__, "scipy": scipy.__version__},
           "wall_sec": round(time.perf_counter() - t0, 3), "cpu_sec": round(time.process_time() - c0, 3), "seeds": "34400..34549",
           "rational_lift": {"verified_all": lift_ok, "non_unit_priors": nup, "priors_below_1": pb, "priors_above_1": pa, "non_unit_lik_rows": nul, "seed_34402_one_minus_sum": s34402, "dropped_dom_d": dd_t, "dropped_dom_e": de_t},
           "oracles": {"O1": o1, "O2": o2_err <= 1e-9, "O2_max_rel_err": o2_err, "O3": o3_ok},
           "reversals": {"exact_total": tot_ex, "grid_total": tot_gr, "missed": tot_miss, "missed_frac": miss_f, "exact_hist": ex_h, "grid_hist": gr_h},
           "discrepancies": {"adjacent_count": len(adj), "genuine_count": len(gen), "adjacent": adj, "genuine": gen},
           "bins": [{"bin": f"[{b/10:.1f},{(b+1)/10:.1f}]", "grid_flt_dis": bgf[b][1], "grid_flt_n": bgf[b][0], "grid_flt_frac": bgf[b][1]/bgf[b][0], "grid_rat_dis": bgr[b][1], "grid_rat_frac": bgr[b][1]/bgr[b][0], "matched_cont_frac": float(bmc[b]/15), "zero_cont_frac": float(bzc[b]/15)} for b in range(10)],
           "overall": {"grid_flt_frac": sum(x[1] for x in bgf)/7650, "grid_rat_frac": sum(x[1] for x in bgr)/7650, "matched_cont_frac": float(sum(bmc)/150), "zero_cont_frac": float(sum(bzc)/150)},
           "s344_d_certified_pairs": s344, "decision": dec}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DONE dec={dec} O1={o1} O2={o2_err<=1e-9}({o2_err:.2e}) O3={o3_ok} lift={lift_ok}({nup},{pb},{pa},{nul},{s34402}) rev={tot_gr}/{tot_ex}(miss={tot_miss}) top={top_cont:.4f} disc={len(adj)}/{len(gen)} s344={s344}/7650 wall={out['wall_sec']}s cpu={out['cpu_sec']}s")
if __name__ == "__main__": main()
