"""P15 / L10 probe: exact branch-and-bound strict oracle with Loewner subtree bound (#2618)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import torch

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("p2605", ROOT / "reports/p15-l10-exact-coverage/probe.py")
p2605 = importlib.util.module_from_spec(_s); _s.loader.exec_module(p2605)
p2526 = p2605.load_mod("p2526", "reports/p15-l10-local-exchange/probe.py")
p2544 = p2605.load_mod("p2544", "reports/p15-l10-sandwich-weights/probe.py")


def mat_det_tradj(s: tuple[int, int, int, int, int, int]) -> tuple[int, int]:
    s00, s01, s02, s11, s12, s22 = s
    m00, m11, m22 = s11 * s22 - s12 * s12, s00 * s22 - s02 * s02, s00 * s11 - s01 * s01
    D = s00 * m00 - s01 * (s01 * s22 - s12 * s02) + s02 * (s01 * s12 - s11 * s02)
    return D, m00 + m11 + m22


def prep_gram(V: list[list[int]]):
    G = [(v[0] * v[0], v[0] * v[1], v[0] * v[2], v[1] * v[1], v[1] * v[2], v[2] * v[2]) for v in V]
    suf = [(0, 0, 0, 0, 0, 0)] * (len(V) + 1)
    for i in range(len(V) - 1, -1, -1):
        suf[i] = tuple(G[i][k] + suf[i + 1][k] for k in range(6))
    return G, suf


def staircase_steps(Ds: list[int], Bs: list[Fraction], R_idx: list[int]):
    by_a: dict[int, Fraction] = {}
    for r in R_idx:
        by_a[Ds[r]] = max(by_a.get(Ds[r], Fraction(0)), Bs[r])
    sa = sorted(by_a); sb = [by_a[k] for k in sa]
    for i in range(len(sb) - 2, -1, -1): sb[i] = max(sb[i], sb[i + 1])
    steps = [(None, sb[0])] + [(sa[i], sb[i + 1]) for i in range(len(sa) - 1)] + [(sa[-1], None)]
    return steps


def cmp_gt(D: int, H: int, ai: int | None, bi: Fraction | None, T0: Fraction, a: int, b: int, iv_aT0) -> int | None:
    """Return +1 if (A>T*ai and B>T*bi), -1 if <= on either, None if UNKNOWN (no false prune)."""
    if b == 1:
        tn, td = (1, 1) if a == 0 else (T0.numerator, T0.denominator)
        if ai is not None and D * td <= tn * ai: return -1
        if bi is not None and (D ** 3) * td * bi.denominator <= (H ** 3) * tn * bi.numerator: return -1
        return 1
    unk = False
    if ai is not None:
        ca = p2605.cmp_ratio(Fraction(D, ai), T0, a, b, iv_aT0)
        if ca is None: unk = True
        elif ca <= 0: return -1
    if bi is not None:
        cb = p2605.cmp_ratio((Fraction(D, H) ** 3) / bi, T0, a, b, iv_aT0)
        if cb is None: unk = True
        elif cb <= 0: return -1
    return None if unk else 1


def bb_query(G, suf, n: int, ai: int | None, bi: Fraction | None, T0: Fraction, a: int, b: int, iv_aT0, *, collect_pruned: bool = False):
    m, nodes, pruned = len(G), 0, []
    cur, saw_unk = [0] * m, False

    def dfs(d: int, rem: int, sfix: tuple[int, int, int, int, int, int]):
        nonlocal nodes, saw_unk
        nodes += 1
        if rem == 0 or d == m - 1:
            if d == m - 1:
                cur[d] = rem
                g = G[d]; s = tuple(sfix[k] + rem * g[k] for k in range(6))
            else:
                for j in range(d, m): cur[j] = 0
                s = sfix
            D, H = mat_det_tradj(s)
            if D <= 0: return None
            res = cmp_gt(D, H, ai, bi, T0, a, b, iv_aT0)
            if res == 1: return tuple(cur)
            if res is None: saw_unk = True
            return None
        sf = suf[d]; sup = tuple(sfix[k] + rem * sf[k] for k in range(6))
        Du, Hu = mat_det_tradj(sup)
        if Du <= 0 or cmp_gt(Du, Hu, ai, bi, T0, a, b, iv_aT0) == -1:
            if collect_pruned: pruned.append((d, tuple(cur[:d]), rem))
            return None
        g = G[d]
        for c_val in range(rem, -1, -1):
            cur[d] = c_val
            sn = tuple(sfix[k] + c_val * g[k] for k in range(6))
            wit = dfs(d + 1, rem - c_val, sn)
            if wit is not None: return wit
        return None

    wit = dfs(0, n, (0, 0, 0, 0, 0, 0))
    status = "EXISTS" if wit is not None else ("UNKNOWN" if saw_unk else "NONE")
    return status, wit, nodes, pruned


def enum_query_ans(Ds: list[int], Bs: list[Fraction], ai: int | None, bi: Fraction | None, T0: Fraction, a: int, b: int, iv_aT0) -> str:
    saw_unk = False
    for D, B in zip(Ds, Bs):
        if b == 1:
            tn, td = (1, 1) if a == 0 else (T0.numerator, T0.denominator)
            if (ai is None or D * td > tn * ai) and (bi is None or B * td > tn * bi):
                return "EXISTS"
        else:
            ca = 1 if ai is None else p2605.cmp_ratio(Fraction(D, ai), T0, a, b, iv_aT0)
            if ca is not None and ca <= 0: continue
            cb = 1 if bi is None else p2605.cmp_ratio(B / bi, T0, a, b, iv_aT0)
            if cb is not None and cb <= 0: continue
            if ca == 1 and cb == 1: return "EXISTS"
            saw_unk = True
    return "UNKNOWN" if saw_unk else "NONE"


def verify_pruned(V, pruned, ai, bi, T0, a, b, iv_aT0) -> tuple[bool, int]:
    m, p, checked = len(V), len(V[0]), 0
    for d, pref, rem in pruned:
        checked += 1
        for tail in p2526.compositions(m - d, rem):
            D, H = p2605.det_tradj(V, pref + tail, p)
            if D > 0 and cmp_gt(D, H, ai, bi, T0, a, b, iv_aT0) == 1:
                return False, checked
    return True, checked


def run_instance(fam: str, idx: int, n: int, *, tier: int, do_o2: bool, do_o3: bool):
    F = torch.randn(6, 3, generator=torch.Generator().manual_seed((7100 if fam == "F2" else 7200) + idx), dtype=torch.float64)
    V = [[round(100.0 * float(v)) for v in row] for row in F.tolist()]
    comps, Ds, Hs, _, objs_f = p2605.enum_exact(V, n, 100, p2526.compositions)
    Bs = [Fraction(D, H) ** 3 for D, H in zip(Ds, Hs)]
    R_idx = [e[2] for e in p2544.extreme_envelope(objs_f, p2526)[0]]
    T_C = max(min(max(Fraction(1), Fraction(Ds[z], Ds[r]), Bs[z] / Bs[r]) for r in R_idx) for z in range(len(Ds)))
    T_Lx = Fraction(max(Ds), min(Ds))
    steps = staircase_steps(Ds, Bs, R_idx)
    G, suf = prep_gram(V)
    total_comp = math.comb(n + 5, 5)
    tests = [("0", Fraction(1), 0, 1)]
    if tier == 1:
        if T_C > 1:
            tests += [("C", T_C, 1, 1), ("C_minus", T_C, 999999, 1000000), ("C_plus", T_C, 1000001, 1000000)]
        if T_Lx > 1 and (T_C.numerator ** 100) * T_Lx.denominator != T_Lx.numerator * (T_C.denominator ** 100):
            tests.append(("0.01_Lx", T_Lx, 1, 100))
    else:
        tests.append(("C", T_C, 1, 1))
    pairs_out, o1_ok, o2_ok, o2_sub, o3_ok, o3_q = [], True, True, 0, True, 0
    for lbl, T0, a_e, b_e in tests:
        iv_aT0 = None if b_e in (1, 100) else a_e * (mp.iv.log(mp.iv.mpf(T0.numerator)) - mp.iv.log(mp.iv.mpf(T0.denominator)))
        t_q0 = time.perf_counter()
        q_nodes, any_exists, any_unk = 0, False, False
        for ai, bi in steps:
            st, wit, nd, pr = bb_query(G, suf, n, ai, bi, T0, a_e, b_e, iv_aT0, collect_pruned=do_o2)
            q_nodes += nd
            if st == "EXISTS":
                any_exists = True
                Dw, Hw = p2605.det_tradj(V, wit, 3)
                if Dw <= 0 or cmp_gt(Dw, Hw, ai, bi, T0, a_e, b_e, iv_aT0) != 1: o1_ok = False
            elif st == "UNKNOWN":
                any_unk = True
            if do_o2:
                ok_p, n_p = verify_pruned(V, pr, ai, bi, T0, a_e, b_e, iv_aT0)
                o2_ok = o2_ok and ok_p; o2_sub += n_p
            if do_o3:
                o3_q += 1
                if st != enum_query_ans(Ds, Bs, ai, bi, T0, a_e, b_e, iv_aT0): o3_ok = False
        q_wall = time.perf_counter() - t_q0
        bb_dec = False if any_exists else (None if any_unk else True)
        if b_e == 1:
            ref_dec = T_C <= (Fraction(1) if a_e == 0 else T0)
        elif b_e == 100:
            ref_dec = (T_C.numerator ** 100) * T0.denominator <= T0.numerator * (T_C.denominator ** 100)
        else:
            ref_dec = a_e > b_e
        if bb_dec != ref_dec or (lbl in ("0", "C") and any_unk): o1_ok = False
        pairs_out.append({"family": fam, "idx": idx, "n": n, "delta_lbl": lbl, "Z_n": len(Ds), "C_n5": total_comp,
                          "K_plus_1": len(steps), "nodes": q_nodes, "rho": q_nodes / total_comp,
                          "rho_per_q": q_nodes / (len(steps) * total_comp), "bb_dec": bb_dec, "ref_dec": ref_dec,
                          "unknown": any_unk, "wall_sec": round(q_wall, 6)})
    return pairs_out, o1_ok, o2_ok, o2_sub, o3_ok, o3_q


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    cs = json.loads((ROOT / "reports/p15-l10-certified-sandwich/results.json").read_text(encoding="utf-8"))
    ref2605 = json.loads((ROOT / "reports/p15-l10-exact-coverage/results.json").read_text(encoding="utf-8"))
    ref_map = {(r["family"], r["idx"], r["n"], dl): v["E"] for r in ref2605["per_instance"] for dl, v in r["by_delta"].items()}
    t1_pairs, t2_pairs = [], []
    o1_ok, o2_ok, o2_sub_t1, o2_sub_t2, o3_ok, o3_q = True, True, 0, 0, True, 0
    for k_idx, item in enumerate(cs["per_instance"]):
        ps, ok1, ok2, sub, ok3, nq = run_instance(item["family"], item["idx"], item["n"], tier=1, do_o2=(k_idx < 5), do_o3=True)
        for p in ps:
            if p["bb_dec"] != ref_map[(p["family"], p["idx"], p["n"], p["delta_lbl"])]: ok1 = False
        o1_ok, o2_ok, o2_sub_t1, o3_ok, o3_q = o1_ok and ok1, o2_ok and ok2, o2_sub_t1 + sub, o3_ok and ok3, o3_q + nq
        t1_pairs.extend(ps)
    t2_n20_seen = 0
    for fam in ("F2", "F4"):
        for n in (10, 14, 20):
            for idx in range(10):
                do_o2 = (n == 20 and t2_n20_seen < 2)
                if do_o2: t2_n20_seen += 1
                ps, ok1, ok2, sub, _, _ = run_instance(fam, idx, n, tier=2, do_o2=do_o2, do_o3=False)
                o1_ok, o2_ok, o2_sub_t2 = o1_ok and ok1, o2_ok and ok2, o2_sub_t2 + sub
                t2_pairs.extend(ps)
    def agg(ps):
        return {"pairs": len(ps), "med_rho": statistics.median(p["rho"] for p in ps), "max_rho": max(p["rho"] for p in ps),
                "med_rho_per_q": statistics.median(p["rho_per_q"] for p in ps), "med_nodes": statistics.median(p["nodes"] for p in ps),
                "max_nodes": max(p["nodes"] for p in ps), "med_K_plus_1": statistics.median(p["K_plus_1"] for p in ps),
                "med_Z_n": statistics.median(p["Z_n"] for p in ps), "C_n5": ps[0]["C_n5"] if len({p["C_n5"] for p in ps}) == 1 else None,
                "mismatches": sum(p["bb_dec"] != p["ref_dec"] for p in ps), "unknown": sum(p["unknown"] for p in ps),
                "wall_sec": round(sum(p["wall_sec"] for p in ps), 4)}
    t1_grp = {k: agg([p for p in t1_pairs if f"{p['family']}_n{p['n']}" == k]) for k in ("F2_n4", "F2_n6", "F4_n5", "F4_n7")}
    t2_grp = {f"{fam}_n{n}": agg([p for p in t2_pairs if p["family"] == fam and p["n"] == n]) for fam in ("F2", "F4") for n in (10, 14, 20)}
    t2_by_d = {f"{fam}_n{n}_{dl}": agg([p for p in t2_pairs if p["family"] == fam and p["n"] == n and p["delta_lbl"] == dl]) for fam in ("F2", "F4") for n in (10, 14, 20) for dl in ("0", "C")}
    all_ok = o1_ok and o2_ok and o3_ok
    f2_20, f4_20 = t2_grp["F2_n20"]["med_rho"], t2_grp["F4_n20"]["med_rho"]
    dec_f2 = t2_grp["F2_n10"]["med_rho"] > t2_grp["F2_n14"]["med_rho"] > f2_20
    dec_f4 = t2_grp["F4_n10"]["med_rho"] > t2_grp["F4_n14"]["med_rho"] > f4_20
    dec = "BB-GO" if (all_ok and f2_20 <= 0.10 and f4_20 <= 0.10) else ("BB-SCALING" if (all_ok and dec_f2 and dec_f4) else "BB-NO-GO")
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__, "mpmath": mp.__version__},
           "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "seeds": {"F2": "7100..7149 (T1), 7100..7109 (T2)", "F4": "7200..7249 (T1), 7200..7209 (T2)", "L": 100},
           "oracles": {"O1": {"pass": o1_ok}, "O2": {"pass": o2_ok, "pruned_subtrees_t1": o2_sub_t1, "pruned_subtrees_t2": o2_sub_t2, "pruned_subtrees_total": o2_sub_t1 + o2_sub_t2},
                       "O3": {"pass": o3_ok, "queries_checked": o3_q}},
           "decision": dec, "tier1_combined": agg(t1_pairs), "tier1_by_group": t1_grp, "tier2_by_group": t2_grp, "tier2_by_delta": t2_by_d,
           "tier1_pairs": t1_pairs, "tier2_pairs": t2_pairs}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": dec, "oracles": out["oracles"], "tier1": out["tier1_combined"], "tier2": {k: {"med_rho": v["med_rho"], "max_rho": v["max_rho"], "wall_sec": v["wall_sec"]} for k, v in t2_grp.items()}, "wall_sec": out["wall_sec"], "cpu_sec": out["cpu_sec"]}, indent=2))


if __name__ == "__main__":
    main()
