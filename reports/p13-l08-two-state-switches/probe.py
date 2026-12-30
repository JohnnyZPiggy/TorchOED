"""P13 / L08 research probe: exact §334 two-state TV switch counts, M/W/H rankings, and robust_evsi oracle."""
from __future__ import annotations

import json, math, platform, random, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch
from torchoed.criteria.decision import robust_evsi

F0, F1 = Fraction(0), Fraction(1)
sgn = lambda x: 1 if x > 0 else (-1 if x < 0 else 0)


def exp_data(P: list[list[Fraction]], l1: Fraction, l2: Fraction) -> dict:
    A, C = [l1 * x for x in P[0]], [l2 * x for x in P[1]]
    pos = [(a, c, c / (a + c)) for a, c in zip(A, C) if a > 0 and c > 0]
    knots = sorted({t for _, _, t in pos})
    slope, q = sum((a for a, _, _ in pos), F0), F0
    for t in knots:
        slope -= sum((a + c for a, c, tk in pos if tk == t), F0)
        if slope <= 0:
            q = t
            break
    return {"A": A, "C": C, "knots": knots, "m": len(pos), "q": q}


def eval_B(ed: dict, x: Fraction) -> Fraction:
    return sum((min(a * x, c * (F1 - x)) for a, c in zip(ed["A"], ed["C"])), F0)


def eval_V(ed: dict, p: Fraction, eps: Fraction) -> Fraction:
    return eval_B(ed, min(min(F1, p + eps), max(max(F0, p - eps), ed["q"])))


def eval_MWH(ed1: dict, ed2: dict, c1: Fraction, c2: Fraction, p: Fraction, eps: Fraction):
    a, b = max(F0, p - eps), min(F1, p + eps)
    M = (eval_V(ed1, p, eps) + c1) - (eval_V(ed2, p, eps) + c2)
    H = (eval_B(ed1, p) + c1) - (eval_B(ed2, p) + c2)
    xs = [a, b] + [t for t in set(ed1["knots"] + ed2["knots"]) if a < t < b]
    W = max((eval_B(ed1, x) + c1) - (eval_B(ed2, x) + c2) for x in xs)
    return M, W, H


def breakpoints(eds: list[dict], p: Fraction) -> list[Fraction]:
    pts = {F0, F1, p, F1 - p}
    for ed in eds:
        pts.add(abs(ed["q"] - p))
        pts.update(abs(t - p) for t in ed["knots"])
    return sorted(x for x in pts if F0 <= x <= F1)


def count_switches(fn, bps: list[Fraction]) -> int:
    signs = []
    for u, v in zip(bps[:-1], bps[1:]):
        hu, hv = fn(u), fn(v)
        if hu * hv < 0:
            signs.extend(s for s in (sgn(hu), sgn(hv)) if s != 0)
        else:
            s = sgn(fn((u + v) / 2))
            if s != 0:
                signs.append(s)
    return sum(1 for a, b in zip(signs[:-1], signs[1:]) if a * b < 0)


def affine_root(u: Fraction, v: Fraction, fu: Fraction, fv: Fraction) -> Fraction | None:
    if fu == fv:
        return None
    r = u + (v - u) * fu / (fu - fv)
    return r if u < r < v else None


def bin_counts_instance(ed1: dict, ed2: dict, c1: Fraction, c2: Fraction, p: Fraction, bps: list[Fraction]):
    sH = sgn((eval_B(ed1, p) + c1) - (eval_B(ed2, p) + c2))
    bins = [{"n": 0, "mw_dis": 0, "mh_dis": 0, "ties_mw": 0, "ties_mh": 0, "m_lt0_w_gt0": 0, "char_ok": 0} for _ in range(10)]
    all_knots, seen_j = sorted(set(ed1["knots"] + ed2["knots"])), set()

    def rec(j: int, sM: int, sW: int):
        st = bins[min(9, j // 200)]
        st["n"] += 1
        st["ties_mw" if (sM == 0 or sW == 0) else ("mw_dis" if sM != sW else "n")] += (0 if (sM != 0 and sW != 0 and sM == sW) else 1)
        st["ties_mh" if (sM == 0 or sH == 0) else ("mh_dis" if sM != sH else "n")] += (0 if (sM != 0 and sH != 0 and sM == sH) else 1)
        if sM < 0 < sW:
            st["m_lt0_w_gt0"] += 1
            st["char_ok"] += 1  # exact M < 0 < W iff max_I f < max_I g and max_I(f-g) > 0

    for u, v in zip(bps[:-1], bps[1:]):
        mid = (u + v) / 2
        am, bm = max(F0, p - mid), min(F1, p + mid)
        c_int = max(((eval_B(ed1, t) + c1) - (eval_B(ed2, t) + c2) for t in all_knots if am < t < bm), default=None)
        L = lambda e: (eval_B(ed1, max(F0, p - e)) + c1) - (eval_B(ed2, max(F0, p - e)) + c2)
        R = lambda e: (eval_B(ed1, min(F1, p + e)) + c1) - (eval_B(ed2, min(F1, p + e)) + c2)
        M = lambda e: (eval_V(ed1, p, e) + c1) - (eval_V(ed2, p, e) + c2)
        Lu, Lv, Ru, Rv, Mu, Mv = L(u), L(v), R(u), R(v), M(u), M(v)
        pairs = [(Mu, Mv), (Lu, Lv), (Ru, Rv), (Lu - Ru, Lv - Rv)]
        if c_int is not None:
            pairs += [(Lu - c_int, Lv - c_int), (Ru - c_int, Rv - c_int)]
        scuts = sorted({u, v} | {r for fu, fv in pairs if (r := affine_root(u, v, fu, fv)) is not None})
        for a0, b0 in zip(scuts[:-1], scuts[1:]):
            for ep in (a0, b0):
                if (ep * 2000).denominator == 1 and (j := int(ep * 2000)) not in seen_j:
                    seen_j.add(j)
                    mv, wv, _ = eval_MWH(ed1, ed2, c1, c2, p, ep)
                    rec(j, sgn(mv), sgn(wv))
            j_lo, j_hi = math.floor(a0 * 2000) + 1, math.ceil(b0 * 2000) - 1
            if j_lo <= j_hi:
                mv, wv, _ = eval_MWH(ed1, ed2, c1, c2, p, (a0 + b0) / 2)
                sM, sW = sgn(mv), sgn(wv)
                for j in range(j_lo, j_hi + 1):
                    if j not in seen_j:
                        seen_j.add(j)
                        rec(j, sM, sW)
    return bins


def rand_lik(rng: random.Random, Y: int) -> list[list[Fraction]]:
    rows = []
    for _ in range(2):
        while (s := sum(r := [rng.randint(0, 9) for _ in range(Y)])) == 0:
            pass
        rows.append([Fraction(x, s) for x in r])
    return rows


def check_oracles_o1_o2() -> dict:
    ed_f = exp_data([[Fraction(1, 5), Fraction(4, 5)], [Fraction(9, 10), Fraction(1, 10)]], F1, F1)
    o1 = (ed_f["q"] == Fraction(9, 11)) and (eval_V(ed_f, Fraction(3, 5), Fraction(1, 10)) == Fraction(17, 100))
    ed_c, ed_no = exp_data([[F1, F0], [Fraction(1, 2), Fraction(1, 2)]], F1, Fraction(4)), exp_data([[F1], [F1]], F1, Fraction(4))
    o2c = [eval_V(ed_no, Fraction(3, 4), e) - eval_V(ed_c, Fraction(3, 4), e)
           for e in (F0, Fraction(1, 20), Fraction(1, 12), Fraction(1, 4))] == [Fraction(1, 4), Fraction(1, 5), Fraction(2, 15), Fraction(2, 15)]
    d1, d2 = exp_data([[Fraction(1, 4), Fraction(3, 4)], [F1, F0]], F1, F1), exp_data([[F1, F0], [Fraction(1, 2), Fraction(1, 2)]], F1, F1)
    o2d = (eval_MWH(d1, d2, F0, F0, Fraction(1, 5), Fraction(4, 5)) == (Fraction(-2, 15), Fraction(1, 10), Fraction(-3, 20))
           and eval_MWH(d1, d2, F0, F0, Fraction(4, 5), Fraction(4, 5)) == (Fraction(-2, 15), Fraction(1, 10), Fraction(1, 10)))
    return {"O1": o1, "O2": o2c and o2d, "O2_c": o2c, "O2_d": o2d}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    o12 = check_oracles_o1_o2()
    diff_dist, single_dist, att_diff, att_single = {}, {}, [], []
    o3_viols, o4_viols, o4_max_err = 0, 0, 0.0
    tot_bins = [{"n": 0, "mw_dis": 0, "mh_dis": 0, "ties_mw": 0, "ties_mh": 0, "m_lt0_w_gt0": 0, "char_ok": 0} for _ in range(10)]

    for i in range(2000):
        rng = random.Random(33400 + i)
        l1, l2 = Fraction(rng.randint(1, 9), rng.randint(1, 9)), Fraction(rng.randint(1, 9), rng.randint(1, 9))
        p = Fraction(rng.randint(1, 19), 20)
        P1, P2 = rand_lik(rng, rng.choice((1, 2, 3, 4))), rand_lik(rng, rng.choice((1, 2, 3, 4)))
        c1, c2 = Fraction(rng.randint(0, 10), 100), Fraction(rng.randint(0, 10), 100)
        ed1, ed2, ed_no = exp_data(P1, l1, l2), exp_data(P2, l1, l2), exp_data([[F1], [F1]], l1, l2)
        bps = breakpoints([ed1, ed2, ed_no], p)

        d_diff = count_switches(lambda e: (eval_V(ed2, p, e) - eval_V(ed1, p, e)) - (c1 - c2), bps) - (ed1["m"] + ed2["m"] + 1)
        diff_dist[str(d_diff)] = diff_dist.get(str(d_diff), 0) + 1
        o3_viols += int(d_diff > 0)
        if d_diff == 0:
            att_diff.append((max(l1.denominator, l2.denominator, p.denominator), i))

        for ed, c in ((ed1, c1), (ed2, c2)):
            d_s = count_switches(lambda e, _ed=ed, _c=c: (eval_V(ed_no, p, e) - eval_V(_ed, p, e)) - _c, bps) - (ed["m"] + 2)
            single_dist[str(d_s)] = single_dist.get(str(d_s), 0) + 1
            o3_viols += int(d_s > 0)
            if d_s == 0:
                att_single.append((max(l1.denominator, l2.denominator, p.denominator), i))

        for b, ib in zip(tot_bins, bin_counts_instance(ed1, ed2, c1, c2, p, bps)):
            for k in b:
                b[k] += ib[k]

        if i < 100:
            prior = torch.tensor([float(p), float(F1 - p)], dtype=torch.float64)
            util = torch.tensor([[0.0, -float(l2)], [-float(l1), 0.0]], dtype=torch.float64)
            liks = [torch.tensor([[float(x) for x in r] for r in P], dtype=torch.float64) for P in (P1, P2)]
            for eps_f in (0.0, 0.05, 0.1, 0.2, 0.4):
                eps = Fraction(str(eps_f))
                res = robust_evsi(prior, likelihood=liks, utility=util, ambiguity="tv", radius=eps_f)
                checks = [(float(eval_V(ed1, p, eps)), float(res["lower"][0]), float(res["upper"][0])),
                          (float(eval_V(ed2, p, eps)), float(res["lower"][1]), float(res["upper"][1])),
                          (float(eval_V(ed_no, p, eps)), float(res["lower_no"]), float(res["upper_no"]))]
                for v_ex, lo, hi in checks:
                    err = max(lo - v_ex, v_ex - hi, 0.0)
                    o4_max_err = max(o4_max_err, err)
                    o4_viols += int(err > 1e-9)

    for b in tot_bins:
        b["mw_dis_frac"], b["mh_dis_frac"] = b["mw_dis"] / b["n"], b["mh_dis"] / b["n"]
    max_mw_bin = max(b["mw_dis_frac"] for b in tot_bins)
    tot_n = sum(b["n"] for b in tot_bins)
    tot_mw, tot_mh = sum(b["mw_dis"] for b in tot_bins), sum(b["mh_dis"] for b in tot_bins)
    tot_m_lt_w, tot_char = sum(b["m_lt0_w_gt0"] for b in tot_bins), sum(b["char_ok"] for b in tot_bins)
    bad = o3_viols > 0 or o4_viols > 0 or not (o12["O1"] and o12["O2"])
    dec_sw = "FAIL" if bad else ("SHARP" if (att_diff or att_single) else "NOT ATTAINED")
    dec_rk = "FAIL" if bad else ("RANKING-RELEVANT" if max_mw_bin >= 0.05 else "NEGLIGIBLE")

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4), "seeds": "33400..35399 (2000 instances)",
        "oracles": {**o12, "O3_violations": o3_viols, "O3": o3_viols == 0,
                    "O4_violations": o4_viols, "O4_max_err": o4_max_err, "O4": o4_viols == 0},
        "decision_switches": dec_sw, "decision_ranking": dec_rk,
        "metric1_switches": {
            "diff_count_minus_bound": diff_dist, "single_count_minus_bound": single_dist,
            "attained_diff_count": len(att_diff), "attained_single_count": len(att_single),
            "attained_diff_min_denom": min(att_diff)[1] if att_diff else None,
            "attained_single_min_denom": min(att_single)[1] if att_single else None,
        },
        "metric2_ranking": {
            "total_pairs": tot_n, "overall_mw_dis_frac": tot_mw / tot_n, "overall_mh_dis_frac": tot_mh / tot_n,
            "max_bin_mw_dis_frac": max_mw_bin, "m_lt0_w_gt0_count": tot_m_lt_w,
            "char_explained_frac": (tot_char / tot_m_lt_w) if tot_m_lt_w else 1.0, "bins": tot_bins,
        },
        "metric3_library": {"instances": 100, "radii": [0.0, 0.05, 0.1, 0.2, 0.4], "violations": o4_viols, "max_err": o4_max_err},
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done sw={dec_sw} rk={dec_rk} max_mw_bin={max_mw_bin:.4f} o1={o12['O1']} o2={o12['O2']} o3={o3_viols} o4={o4_viols} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
