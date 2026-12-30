"""P15 / L10 research probe: §340 sandwich vs uniform/backbone weight solve counts (#2537, A1)."""
from __future__ import annotations

import bisect, importlib.util, json, platform, statistics, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch
from torchoed.solvers.compound import integer_front_bound

ROOT = Path(__file__).resolve().parents[2]
TAUS, QS_REC, Q_MAX = (1e-3, 1e-4, 1e-6), (11, 21, 41, 81, 161, 321), 321


def load_p2526():
    spec = importlib.util.spec_from_file_location("p2526_probe", ROOT / "reports/p15-l10-local-exchange/probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extreme_envelope(objs: torch.Tensor, p2526):
    env: list[tuple[float, float, int]] = []
    for d, a, idx in reversed(p2526.nondominated_front(objs)):
        while len(env) >= 2 and (env[-1][1] - a) / ((d - a) - (env[-1][0] - env[-1][1])) <= (env[-2][1] - env[-1][1]) / ((env[-1][0] - env[-1][1]) - (env[-2][0] - env[-2][1])) + 1e-12:
            env.pop()
        env.append((d, a, idx))
    knots = [0.0] + [(a0 - a1) / ((d1 - a1) - (d0 - a0)) for (d0, a0, _), (d1, a1, _) in zip(env[:-1], env[1:])] + [1.0]
    r_star, kt = torch.tensor([[d, a] for d, a, _ in env], dtype=torch.float64), torch.tensor(knots, dtype=torch.float64)
    return env, r_star, kt, (kt[:, None] * r_star[None, :, 0] + (1.0 - kt[:, None]) * r_star[None, :, 1]).amax(dim=1)


def omega_exact(lams: list[float], hs: list[float], knots: list[float], h_knots: list[float]) -> float:
    best = 0.0
    for t, ht in zip(knots, h_knots):
        i = max(0, min(bisect.bisect_right(lams, t) - 1, len(lams) - 2))
        a, b = lams[i], lams[i + 1]
        best = max(best, (hs[i] + ((t - a) / (b - a)) * (hs[i + 1] - hs[i]) if b > a else hs[i]) - ht)
    return best


def best_sandwich_cell(lams: list[float], hs: list[float], gr: list[float], gl: list[float]) -> tuple[float, float]:
    best_e, best_t = 0.0, 0.5
    for i in range(len(lams) - 1):
        a, b, ga, gb = lams[i], lams[i + 1], gr[i], gl[i + 1]
        if gb - ga <= 1e-15 or b - a <= 1e-15:
            continue
        t_s = (hs[i] - ga * a - (hs[i + 1] - gb * b)) / (gb - ga)
        if a + 1e-15 < t_s < b - 1e-15:
            err = (hs[i] + ((t_s - a) / (b - a)) * (hs[i + 1] - hs[i])) - (hs[i] + ga * (t_s - a))
            if err > best_e + 1e-15:
                best_e, best_t = err, t_s
    return best_e, best_t


def exact_o4_o5() -> tuple[dict, dict]:
    om_t2 = lambda ls: max(((b - a) ** 2) / 4 for a, b in zip(ls[:-1], ls[1:]))
    u4_t2, s_t2 = om_t2([Fraction(k, 3) for k in range(4)]), [Fraction(0), Fraction(1)]
    for _ in range(2):
        bi = max(range(len(s_t2) - 1), key=lambda i: (((s_t2[i + 1] - s_t2[i]) ** 2) / 4, -s_t2[i]))
        bisect.insort(s_t2, (s_t2[bi] + s_t2[bi + 1]) / 2)
    s4_t2, u4_abs, s3_abs = om_t2(s_t2), Fraction(1, 2) - Fraction(1, 3), Fraction(0)
    o4 = {"pass": (u4_t2 == Fraction(1, 36) and s_t2 == [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1)]
                   and s4_t2 == Fraction(1, 16) and u4_abs == Fraction(1, 6) and s3_abs == 0),
          "u4_t2": str(u4_t2), "s4_t2": str(s4_t2), "s4_t2_grid": [str(x) for x in s_t2], "u4_abs": str(u4_abs)}
    h = lambda t: max(Fraction(1) - t, Fraction(3, 4) - t / 4, t)
    def d_frac(pts, ts):
        ps = sorted(pts, key=lambda p: p[0])
        return max([Fraction(0)] + [min(h(t) - (Fraction(0) if t == 0 else t * ps[j - 1][0]) - (Fraction(0) if t == 1 else (1 - t) * ps[j][1])
                   for t in ts if not (j == 0 and t > 0) and not (j == len(ps) and t < 1)) for j in range(len(ps) + 1)])
    A, B, C = (Fraction(0), Fraction(1)), (Fraction(1, 2), Fraction(3, 4)), (Fraction(1), Fraction(0))
    knots = [Fraction(0), Fraction(1, 3), Fraction(3, 5), Fraction(1)]
    d_lam, d_cac, d_st, om = d_frac([A, C], [Fraction(0), Fraction(1)]), d_frac([A, C], knots), d_frac([A, B, C], knots), Fraction(2, 5)
    o5 = {"pass": (d_lam == 1 and d_cac == Fraction(3, 5) and d_st == Fraction(3, 10) and not (d_lam - d_st <= om) and d_lam - d_cac == om),
          "d_lam": str(d_lam), "d_cont_ac": str(d_cac), "d_star": str(d_st), "omega": str(om)}
    return o4, o5


def summarize(rs: list[dict]) -> dict:
    out: dict = {"count": len(rs), "median_V": statistics.median(r["V"] for r in rs),
                 "median_delta_star": statistics.median(r["delta_star"] for r in rs),
                 "median_delta_hull": statistics.median(r["delta_hull"] for r in rs)}
    for tau in TAUS:
        ts = str(tau)
        for rl in ("U", "S", "B"):
            out[f"med_Q_{rl}_{ts}"] = statistics.median(r["rules"][rl]["Q_tau"][ts] for r in rs)
            out[f"med_disc_{rl}_{ts}"] = statistics.median(r["rules"][rl]["at_tau"][ts][0] for r in rs)
            out[f"med_pdisc_{rl}_{ts}"] = statistics.median(r["rules"][rl]["at_tau"][ts][1] for r in rs)
        rats = [r["rules"]["U"]["Q_tau"][ts] / r["rules"]["S"]["Q_tau"][ts] for r in rs]
        out[f"med_ratio_US_{ts}"], out[f"min_ratio_US_{ts}"] = statistics.median(rats), min(rats)
    for rl in ("U", "S", "B"):
        out[f"rec_{rl}"] = {str(Q): {"med_disc": statistics.median(r["rules"][rl]["rec"][str(Q)][1] for r in rs),
                                     "med_pdisc": statistics.median(r["rules"][rl]["rec"][str(Q)][2] for r in rs)} for Q in QS_REC}
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2526 = load_p2526()
    ref_map = {(r["family"], r["idx"], r["n"]): r for r in json.loads((ROOT / "reports/p15-l10-certificate-limit/results.json").read_text(encoding="utf-8"))["per_instance"]}
    o4, o5 = exact_o4_o5()
    o1_min, o1_max_ex, o1_fail, o2_err, o3_fail, near_ties = float("inf"), -float("inf"), None, 0.0, None, 0
    rows, by_fam = [], {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}
    for fam, seed0, ns in (("F2", 7100, (4, 6)), ("F4", 7200, (5, 7))):
        for idx in range(50):
            open_ns = [n for n in ns if (fam, idx, n) in ref_map]
            if not open_ns:
                continue
            F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed0 + idx), dtype=torch.float64)
            for n in open_ns:
                objs = p2526.enum_nrun(F, n)
                nd_list = p2526.nondominated_front(objs)
                env, r_star, kt, hk = extreme_envelope(objs, p2526)
                k_list, hk_list, star_ids = kt.tolist(), hk.tolist(), {e[2] for e in env}
                d_star, rr = float(integer_front_bound(r_star, kt, hk)["delta"]), ref_map[(fam, idx, n)]
                if (d_star > rr["delta_c"][5] + 1e-12 or d_star < rr["delta_hull"] - 1e-6) and o3_fail is None:
                    o3_fail = {"family": fam, "idx": idx, "n": n, "d_star": d_star, "c5": rr["delta_c"][5], "hull": rr["delta_hull"]}
                cache: dict[float, tuple[float, float, float, tuple[float, float], int]] = {}
                def solve_t(t: float):
                    if t not in cache:
                        om_t = 1.0 - t
                        phis = [t * d + om_t * a for d, a, _ in nd_list]
                        pmax = max(phis)
                        ties = [k for k, v in enumerate(phis) if v >= pmax - 1e-12]
                        bk = max(ties, key=(lambda k: (nd_list[k][1], nd_list[k][0])) if t == 1.0 else (lambda k: (nd_list[k][0], nd_list[k][1])))
                        slopes = [nd_list[k][0] - nd_list[k][1] for k in ties]
                        d_b, a_b, idx_b = nd_list[bk]
                        cache[t] = (pmax, min(slopes), max(slopes), (d_b, a_b), idx_b)
                    return cache[t]
                inst_nt = False
                def eval_grid(lams: list[float], rule: str, q_lab: int):
                    nonlocal o1_min, o1_max_ex, o1_fail, inst_nt
                    hs, zs = [], []
                    for t in lams:
                        ht, _, _, z, bi = solve_t(t)
                        inst_nt = inst_nt or (bi not in star_ids)
                        hs.append(ht); zs.append(z)
                    r_q = torch.tensor(zs, dtype=torch.float64)
                    d_q = float(integer_front_bound(r_q, torch.tensor(lams, dtype=torch.float64), torch.tensor(hs, dtype=torch.float64))["delta"])
                    d_cont = float(integer_front_bound(r_q, kt, hk)["delta"])
                    om = omega_exact(lams, hs, k_list, hk_list)
                    disc, pdisc = d_q - d_cont, d_cont - d_star
                    o1_min, o1_max_ex = min(o1_min, disc), max(o1_max_ex, disc - om)
                    if (disc < -1e-12 or disc > om + 1e-12) and o1_fail is None:
                        o1_fail = {"family": fam, "idx": idx, "n": n, "rule": rule, "Q": q_lab, "disc": disc, "omega": om}
                    return d_q, disc, pdisc, om
                res_r: dict[str, dict] = {}
                q_u, rec_u, at_u = {str(t): Q_MAX for t in TAUS}, {}, {}
                for Q in range(2, Q_MAX + 1):
                    vals = eval_grid(torch.linspace(0.0, 1.0, Q, dtype=torch.float64).tolist(), "U", Q)
                    if Q == 11: o2_err = max(o2_err, abs(vals[0] - rr["delta_b"]))
                    if Q == 321: o2_err = max(o2_err, abs(vals[0] - rr["delta_c"][5]))
                    if Q in QS_REC: rec_u[str(Q)] = list(vals)
                    for tau in TAUS:
                        if str(tau) not in at_u and vals[0] <= d_star + tau:
                            q_u[str(tau)], at_u[str(tau)] = Q, [vals[1], vals[2]]
                for tau in TAUS: at_u.setdefault(str(tau), rec_u["321"][1:3])
                res_r["U"] = {"Q_tau": q_u, "rec": rec_u, "at_tau": at_u}
                for rule in ("S", "B"):
                    lams, bb, done = [0.0, 1.0], [0.0, 1.0], False
                    q_t, rec, at_t = {str(t): Q_MAX for t in TAUS}, {}, {}
                    lv = eval_grid(lams, rule, 2)
                    for tau in TAUS:
                        if lv[0] <= d_star + tau: q_t[str(tau)], at_t[str(tau)] = 2, [lv[1], lv[2]]
                    for Q in range(3, Q_MAX + 1):
                        if not done:
                            if rule == "B" and (Q % 2 == 0):
                                bi = max(range(len(bb) - 1), key=lambda i: (bb[i + 1] - bb[i], -bb[i]))
                                t_new = 0.5 * (bb[bi] + bb[bi + 1]); bisect.insort(bb, t_new)
                                if all(abs(t_new - x) > 1e-15 for x in lams): bisect.insort(lams, t_new)
                            else:
                                err, t_new = best_sandwich_cell(lams, [solve_t(t)[0] for t in lams], [solve_t(t)[2] for t in lams], [solve_t(t)[1] for t in lams])
                                if err <= 1e-15: done = True
                                else: bisect.insort(lams, t_new)
                            lv = eval_grid(lams, rule, Q)
                        if Q in QS_REC: rec[str(Q)] = list(lv)
                        for tau in TAUS:
                            if str(tau) not in at_t and lv[0] <= d_star + tau: q_t[str(tau)], at_t[str(tau)] = Q, [lv[1], lv[2]]
                    for tau in TAUS: at_t.setdefault(str(tau), rec["321"][1:3])
                    res_r[rule] = {"Q_tau": q_t, "rec": rec, "at_tau": at_t}
                near_ties += int(inst_nt)
                row = {"family": fam, "idx": idx, "n": n, "V": len(env), "delta_star": d_star, "delta_hull": rr["delta_hull"], "near_tie": inst_nt, "rules": res_r}
                rows.append(row); by_fam[f"{fam}_n{n}"].append(row)
    comb = summarize(rows)
    o1p, o2p, o3p = (o1_fail is None), (len(rows) == 77 and o2_err <= 1e-9), (o3_fail is None)
    all_ok = o1p and o2p and o3p and o4["pass"] and o5["pass"]
    decision = "SANDWICH-GO" if (all_ok and comb["med_ratio_US_0.0001"] >= 2.0) else ("NO-GO" if all_ok else "FAIL")
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__},
           "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
           "seeds": {"F2": "7100..7149", "F4": "7200..7249"}, "near_tie_count": near_ties,
           "oracles": {"O1_prime": o1p, "O1_min_disc": o1_min, "O1_max_excess": o1_max_ex, "O1_fail": o1_fail,
                       "O2": o2p, "O2_max_err": o2_err, "O3": o3p, "O3_fail": o3_fail, "O4": o4, "O5": o5},
           "decision": decision, "combined": comb, "by_family": {k: summarize(v) for k, v in by_fam.items()}, "per_instance": rows}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} med_ratio_1e-4={comb['med_ratio_US_0.0001']:.3f} O1'={o1p} O2={o2p}({o2_err:.2e}) O3={o3p} O4={o4['pass']} O5={o5['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
