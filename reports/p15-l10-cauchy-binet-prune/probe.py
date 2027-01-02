"""P15 / L10 probe: Cauchy-Binet allocation-mass determinant prune vs Loewner (#2636)."""
from __future__ import annotations
import importlib.util, json, math, platform, statistics, subprocess, sys, time
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import mpmath as mp
import torch

ROOT = Path(__file__).resolve().parents[2]
def _load(name: str, rel: str):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
p2618 = _load("p2618", "reports/p15-l10-exact-bb-oracle/probe.py")
p2605, p2526, p2544 = p2618.p2605, p2618.p2526, p2618.p2544

def _det3(a: list[int], b: list[int], c: list[int]) -> int:
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])

def prep_cb(V: list[list[int]], n: int):
    triples = [(I, d3 * d3) for I in combinations(range(len(V)), 3) if (d3 := _det3(V[I[0]], V[I[1]], V[I[2]]))]
    by_d = [[(tuple(i for i in I if i < d), sum(i >= d for i in I), w) for I, w in triples] for d in range(len(V) - 1)]
    p_tab = [[1] * (n + 1)] + [[((r // q) ** (q - r % q)) * ((r // q + 1) ** (r % q)) for r in range(n + 1)] for q in (1, 2, 3)]
    return by_d, p_tab, len(triples)

def _eval_ucb(entries, p_tab, cur: list[int], rem: int) -> int:
    tot = 0
    for fx, q, w in entries:
        pr = p_tab[q][rem]
        if pr:
            for i in fx:
                pr *= cur[i]
                if not pr: break
            if pr: tot += w * pr
    return tot

def _cmp_a_prune(D: int, ai: int | None, T0: Fraction, a: int, b: int, iv_aT0) -> bool:
    if D <= 0: return True
    if ai is None: return False
    if b == 1:
        tn, td = (1, 1) if a == 0 else (T0.numerator, T0.denominator)
        return D * td <= tn * ai
    ca = p2605.cmp_ratio(Fraction(D, ai), T0, a, b, iv_aT0)
    return ca is not None and ca <= 0

def _cmp_b_prune(D: int, H: int, bi: Fraction | None, T0: Fraction, a: int, b: int, iv_aT0) -> bool:
    if D <= 0: return True
    if bi is None: return False
    if b == 1:
        tn, td = (1, 1) if a == 0 else (T0.numerator, T0.denominator)
        return (D ** 3) * td * bi.denominator <= (H ** 3) * tn * bi.numerator
    cb = p2605.cmp_ratio((Fraction(D, H) ** 3) / bi, T0, a, b, iv_aT0)
    return cb is not None and cb <= 0

def bb_query_cb(G, suf, by_d, p_tab, n: int, ai: int | None, bi: Fraction | None, T0: Fraction, a: int, b: int, iv_aT0, o2_max=None):
    m, nodes, cur, saw_unk = len(G), 0, [0] * len(G), False
    n_int = n_pruned = n_a_extra = o2_chk = o2_viol = 0
    def dfs(d: int, rem: int, sfix: tuple[int, int, int, int, int, int]):
        nonlocal nodes, saw_unk, n_int, n_pruned, n_a_extra, o2_chk, o2_viol
        nodes += 1
        if rem == 0 or d == m - 1:
            if d == m - 1:
                cur[d] = rem; g = G[d]; s = tuple(sfix[k] + rem * g[k] for k in range(6))
            else:
                for j in range(d, m): cur[j] = 0
                s = sfix
            D, H = p2618.mat_det_tradj(s)
            if D <= 0: return None
            res = p2618.cmp_gt(D, H, ai, bi, T0, a, b, iv_aT0)
            if res == 1: return tuple(cur)
            if res is None: saw_unk = True
            return None
        n_int += 1
        u_cb = _eval_ucb(by_d[d], p_tab, cur, rem)
        sf = suf[d]; Du, Hu = p2618.mat_det_tradj(tuple(sfix[k] + rem * sf[k] for k in range(6)))
        if o2_max is not None:
            o2_chk += 1
            if u_cb < o2_max.get((d, tuple(cur[:d])), 0) or u_cb > Du: o2_viol += 1
        if u_cb == 0 or _cmp_a_prune(u_cb, ai, T0, a, b, iv_aT0):
            n_pruned += 1
            if not (Du <= 0 or p2618.cmp_gt(Du, Hu, ai, bi, T0, a, b, iv_aT0) == -1): n_a_extra += 1
            return None
        if _cmp_b_prune(Du, Hu, bi, T0, a, b, iv_aT0):
            n_pruned += 1; return None
        g = G[d]
        for c_val in range(rem, -1, -1):
            cur[d] = c_val
            wit = dfs(d + 1, rem - c_val, tuple(sfix[k] + c_val * g[k] for k in range(6)))
            if wit is not None: return wit
        return None
    wit = dfs(0, n, (0, 0, 0, 0, 0, 0))
    st = "EXISTS" if wit is not None else ("UNKNOWN" if saw_unk else "NONE")
    return st, wit, nodes, (n_int, n_pruned, n_a_extra, o2_chk, o2_viol)

def run_instance(fam: str, idx: int, n: int, *, tier: int, do_o2: bool, do_o3: bool):
    F = torch.randn(6, 3, generator=torch.Generator().manual_seed((7100 if fam == "F2" else 7200) + idx), dtype=torch.float64)
    V = [[round(100.0 * float(v)) for v in row] for row in F.tolist()]
    te0 = time.perf_counter()
    comps, Ds, Hs, _, objs_f = p2605.enum_exact(V, n, 100, p2526.compositions)
    enum_wall = time.perf_counter() - te0
    Bs = [Fraction(D, H) ** 3 for D, H in zip(Ds, Hs)]
    R_idx = [e[2] for e in p2544.extreme_envelope(objs_f, p2526)[0]]
    T_C = max(min(max(Fraction(1), Fraction(Ds[z], Ds[r]), Bs[z] / Bs[r]) for r in R_idx) for z in range(len(Ds)))
    T_Lx, steps, (G, suf), total_comp = Fraction(max(Ds), min(Ds)), p2618.staircase_steps(Ds, Bs, R_idx), p2618.prep_gram(V), math.comb(n + 5, 5)
    ts0 = time.perf_counter(); by_d, p_tab, nz_minors = prep_cb(V, n); cb_setup_wall = time.perf_counter() - ts0
    o2_max = None
    if do_o2:
        o2_max = {}
        for c, D in zip(comps, Ds):
            for d in range(5):
                if D > o2_max.get((d, c[:d]), 0): o2_max[(d, c[:d])] = D
    tests = [("0", Fraction(1), 0, 1)]
    if tier == 1:
        if T_C > 1: tests += [("C", T_C, 1, 1), ("C_minus", T_C, 999999, 1000000), ("C_plus", T_C, 1000001, 1000000)]
        if T_Lx > 1 and (T_C.numerator ** 100) * T_Lx.denominator != T_Lx.numerator * (T_C.denominator ** 100): tests.append(("0.01_Lx", T_Lx, 1, 100))
    else: tests.append(("C", T_C, 1, 1))
    pairs_out, o1_ok, o2_chk_tot, o2_viol_tot, o3_ok, o3_q = [], True, 0, 0, True, 0
    for t_i, (lbl, T0, a_e, b_e) in enumerate(tests):
        iv_aT0 = None if b_e in (1, 100) else a_e * (mp.iv.log(mp.iv.mpf(T0.numerator)) - mp.iv.log(mp.iv.mpf(T0.denominator)))
        tl0 = time.perf_counter()
        l_nodes = sum(p2618.bb_query(G, suf, n, ai, bi, T0, a_e, b_e, iv_aT0)[2] for ai, bi in steps)
        l_wall, tc0 = time.perf_counter() - tl0, time.perf_counter()
        cb_nodes = n_int = n_pruned = n_a_extra = 0; any_exists = any_unk = False
        for ai, bi in steps:
            st, wit, nd_c, (ci, cp, ca, oc, ov) = bb_query_cb(G, suf, by_d, p_tab, n, ai, bi, T0, a_e, b_e, iv_aT0, o2_max)
            cb_nodes += nd_c; n_int += ci; n_pruned += cp; n_a_extra += ca; o2_chk_tot += oc; o2_viol_tot += ov
            if st == "EXISTS":
                any_exists = True; Dw, Hw = p2605.det_tradj(V, wit, 3)
                if Dw <= 0 or p2618.cmp_gt(Dw, Hw, ai, bi, T0, a_e, b_e, iv_aT0) != 1: o1_ok = False
            elif st == "UNKNOWN": any_unk = True
            if do_o3:
                o3_q += 1
                if st != p2618.enum_query_ans(Ds, Bs, ai, bi, T0, a_e, b_e, iv_aT0): o3_ok = False
        cb_wall = (time.perf_counter() - tc0) + (cb_setup_wall if t_i == 0 else 0.0)
        cb_dec = False if any_exists else (None if any_unk else True)
        ref_dec = (T_C <= (Fraction(1) if a_e == 0 else T0)) if b_e == 1 else (((T_C.numerator ** 100) * T0.denominator <= T0.numerator * (T_C.denominator ** 100)) if b_e == 100 else (a_e > b_e))
        if cb_dec != ref_dec or (lbl in ("0", "C") and any_unk): o1_ok = False
        pairs_out.append({"family": fam, "idx": idx, "n": n, "delta_lbl": lbl, "C_n5": total_comp, "K_plus_1": len(steps),
                          "nodes_L": l_nodes, "nodes_CB": cb_nodes, "rho_L": l_nodes / total_comp, "rho_CB": cb_nodes / total_comp,
                          "ratio_CB_L": cb_nodes / l_nodes, "int_nodes_CB": n_int, "pruned_CB": n_pruned, "a_extra_prunes": n_a_extra,
                          "cb_dec": cb_dec, "ref_dec": ref_dec, "unknown": any_unk,
                          "wall_L": round(l_wall, 6), "wall_CB": round(cb_wall, 6), "wall_enum": round(enum_wall if t_i == 0 else 0.0, 6)})
    return pairs_out, nz_minors, o1_ok, o2_chk_tot, o2_viol_tot, o3_ok, o3_q

def main():
    t0, c0 = time.perf_counter(), time.process_time()
    cs = json.loads((ROOT / "reports/p15-l10-certified-sandwich/results.json").read_text(encoding="utf-8"))
    ref2605 = json.loads((ROOT / "reports/p15-l10-exact-coverage/results.json").read_text(encoding="utf-8"))
    ref2618 = json.loads((ROOT / "reports/p15-l10-exact-bb-oracle/results.json").read_text(encoding="utf-8"))
    ref_e = {(r["family"], r["idx"], r["n"], dl): v["E"] for r in ref2605["per_instance"] for dl, v in r["by_delta"].items()}
    ref_l = {(p["family"], p["idx"], p["n"], p["delta_lbl"]): p["nodes"] for p in ref2618["tier1_pairs"] + ref2618["tier2_pairs"]}
    t1_pairs, t2_pairs, nz_rec = [], [], []
    o1_ok = o3_ok = o4_ok = True; o2_chk = o2_viol = o3_q = o4_pairs = 0
    for k_idx, item in enumerate(cs["per_instance"]):
        ps, nz, ok1, oc, ov, ok3, nq = run_instance(item["family"], item["idx"], item["n"], tier=1, do_o2=(k_idx < 5), do_o3=True)
        nz_rec.append({"tier": 1, "family": item["family"], "idx": item["idx"], "n": item["n"], "nonzero_minors": nz})
        for p in ps:
            k = (p["family"], p["idx"], p["n"], p["delta_lbl"])
            ok1 = ok1 and (p["cb_dec"] == ref_e[k]); o4_ok = o4_ok and (p["nodes_L"] == ref_l[k]); o4_pairs += 1
        o1_ok, o2_chk, o2_viol, o3_ok, o3_q = o1_ok and ok1, o2_chk + oc, o2_viol + ov, o3_ok and ok3, o3_q + nq; t1_pairs.extend(ps)
    t2_n20_seen = 0
    for fam in ("F2", "F4"):
        for n in (10, 14, 20):
            for idx in range(10):
                do_o2 = (n == 20 and t2_n20_seen < 2); t2_n20_seen += int(do_o2)
                ps, nz, ok1, oc, ov, _, _ = run_instance(fam, idx, n, tier=2, do_o2=do_o2, do_o3=False)
                nz_rec.append({"tier": 2, "family": fam, "idx": idx, "n": n, "nonzero_minors": nz})
                for p in ps:
                    o4_ok = o4_ok and (p["nodes_L"] == ref_l[(p["family"], p["idx"], p["n"], p["delta_lbl"])]); o4_pairs += 1
                o1_ok, o2_chk, o2_viol = o1_ok and ok1, o2_chk + oc, o2_viol + ov; t2_pairs.extend(ps)
    def agg(ps):
        pr, ax, ni = sum(p["pruned_CB"] for p in ps), sum(p["a_extra_prunes"] for p in ps), sum(p["int_nodes_CB"] for p in ps)
        return {"pairs": len(ps), "med_rho_L": statistics.median(p["rho_L"] for p in ps), "max_rho_L": max(p["rho_L"] for p in ps),
                "med_rho_CB": statistics.median(p["rho_CB"] for p in ps), "max_rho_CB": max(p["rho_CB"] for p in ps),
                "med_ratio_CB_L": statistics.median(p["ratio_CB_L"] for p in ps), "a_extra_prunes": ax, "pruned_CB": pr,
                "int_nodes_CB": ni, "frac_a_of_pruned": (ax / pr if pr else 0.0), "frac_a_of_internal": (ax / ni if ni else 0.0),
                "wall_L": round(sum(p["wall_L"] for p in ps), 4), "wall_CB": round(sum(p["wall_CB"] for p in ps), 4),
                "wall_enum": round(sum(p["wall_enum"] for p in ps), 4)}
    t2_grp = {f"{fam}_n{n}": agg([p for p in t2_pairs if p["family"] == fam and p["n"] == n]) for fam in ("F2", "F4") for n in (10, 14, 20)}
    o2_ok = (o2_viol == 0 and o2_chk > 0); all_ok = o1_ok and o2_ok and o3_ok and o4_ok
    f2_20, f4_20 = t2_grp["F2_n20"], t2_grp["F4_n20"]
    dec = ("CB-GO" if all_ok and f2_20["med_rho_CB"] <= 0.10 and f4_20["med_rho_CB"] <= 0.10 else
           "CB-IMPROVES" if all_ok and f2_20["med_ratio_CB_L"] <= 0.5 and f4_20["med_ratio_CB_L"] <= 0.5 else "CB-NO-GO")
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__, "mpmath": mp.__version__},
           "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "seeds": {"F2": "7100..7149 (T1), 7100..7109 (T2)", "F4": "7200..7249 (T1), 7200..7209 (T2)", "L": 100},
           "oracles": {"O1": {"pass": o1_ok}, "O2": {"pass": o2_ok, "nodes_checked": o2_chk, "violations": o2_viol},
                       "O3": {"pass": o3_ok, "queries_checked": o3_q}, "O4": {"pass": o4_ok, "pairs_checked": o4_pairs}},
           "decision": dec, "tier1_combined": agg(t1_pairs), "tier2_by_group": t2_grp,
           "nonzero_minors_per_instance": nz_rec, "tier1_pairs": t1_pairs, "tier2_pairs": t2_pairs}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": dec, "oracles": out["oracles"], "tier1": out["tier1_combined"], "tier2": t2_grp,
                      "wall_sec": out["wall_sec"], "cpu_sec": out["cpu_sec"]}, indent=2))
if __name__ == "__main__": main()
