"""P13 / L08 probe: certified minimax-regret vs minimax-absolute-risk choices (#2532)."""
from __future__ import annotations

import importlib.util, json, platform, random, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import scipy
import torch
from torchoed.criteria.decision import robust_evsi, robust_risk_difference

ROOT = Path(__file__).resolve().parents[2]
RADII = [j / 10.0 for j in range(1, 11)]


def load_p2522():
    path = ROOT / "reports/p13-l08-multistate-rankings/probe.py"
    spec = importlib.util.spec_from_file_location("p2522_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def knot_oracle_rational() -> dict:
    Pd = ((Fraction(2, 3), Fraction(1, 3)), (Fraction(1, 3), Fraction(2, 3)))
    Pe = ((Fraction(1, 1), Fraction(0, 1)), (Fraction(2, 3), Fraction(1, 3)))
    knots = {Fraction(0), Fraction(1)}
    for P in (Pd, Pe):
        for y in range(len(P[0])):
            s = P[0][y] + P[1][y]
            if s > 0:
                knots.add(P[1][y] / s)

    def risk(P, x: Fraction) -> Fraction:
        return sum(min(P[1][y] * (1 - x), P[0][y] * x) for y in range(len(P[0])))

    vals = [(x, risk(Pd, x), risk(Pe, x)) for x in sorted(knots)]
    Vd = max(bd for _, bd, _ in vals)
    Ve = max(be for _, _, be in vals)
    M = Vd - Ve
    Wde = max(bd - be for _, bd, be in vals)
    Wed = max(be - bd for _, bd, be in vals)
    Gd, Ge = max(Fraction(0), Wde), max(Fraction(0), Wed)

    prior = torch.tensor([0.5, 0.5], dtype=torch.float64)
    util = torch.eye(2, dtype=torch.float64)
    Pd_t = torch.tensor([[float(c) for c in r] for r in Pd], dtype=torch.float64)
    Pe_t = torch.tensor([[float(c) for c in r] for r in Pe], dtype=torch.float64)
    r_de = robust_risk_difference(prior, Pd_t, Pe_t, util, ambiguity="tv", radius=0.5)
    r_ed = robust_risk_difference(prior, Pe_t, Pd_t, util, ambiguity="tv", radius=0.5)
    ev = robust_evsi(prior, [Pd_t, Pe_t], util, ambiguity="tv", radius=0.5)

    exact_ok = (Vd == Fraction(1, 3) and Ve == Fraction(2, 5) and M == Fraction(-1, 15)
                and Wde == Fraction(1, 9) and Wed == Fraction(1, 15)
                and Gd == Fraction(1, 9) and Ge == Fraction(1, 15))
    checks = [
        ("W_de", float(Wde), float(r_de["lower"]), float(r_de["upper"])),
        ("W_ed", float(Wed), float(r_ed["lower"]), float(r_ed["upper"])),
        ("M", float(M), float(r_de["value_lower"]), float(r_de["value_upper"])),
        ("V_d", float(Vd), float(ev["lower"][0]), float(ev["upper"][0])),
        ("V_e", float(Ve), float(ev["lower"][1]), float(ev["upper"][1])),
    ]
    max_lib_err = max(max(abs(lo - v), abs(hi - v)) for _, v, lo, hi in checks)
    return {
        "pass": exact_ok and max_lib_err <= 1e-8,
        "exact_ok": exact_ok, "max_lib_err": max_lib_err,
        "exact": {"V_d": str(Vd), "V_e": str(Ve), "M": str(M), "W_de": str(Wde), "W_ed": str(Wed), "G_d": str(Gd), "G_e": str(Ge)},
        "library": {name: [lo, hi] for name, _, lo, hi in checks},
    }


def eval_family(p2522, K: int, seeds: list[int]) -> tuple[dict, dict | None, float, int]:
    per_rad = {f"{r:.1f}": {"n": 0, "strict_diff": 0, "strict_agree": 0, "tie": 0, "unresolved": 0} for r in RADII}
    tot = {"n": 0, "strict_diff": 0, "strict_agree": 0, "tie": 0, "unresolved": 0}
    o2_fail, o3_min_sum, non_opt = None, float("inf"), 0

    for seed in seeds:
        L, p, P1, P2, _, _ = p2522.rand_instance(random.Random(seed), K)
        rows_de, no1, _ = p2522.solve_instance_radii(L, p, P1, P2, 0.0, 0.0, RADII)
        rows_ed, no2, _ = p2522.solve_instance_radii(L, p, P2, P1, 0.0, 0.0, RADII)
        non_opt += no1 + no2
        prior_t = torch.tensor(p, dtype=torch.float64)
        util_t = torch.tensor(-L, dtype=torch.float64)
        P1_t, P2_t = torch.tensor(P1, dtype=torch.float64), torch.tensor(P2, dtype=torch.float64)

        for rho, (Vd_lp, Ve_lp, _, Wde_lp, _), (_, _, _, Wed_lp, _) in zip(RADII, rows_de, rows_ed):
            o3_min_sum = min(o3_min_sum, Wde_lp + Wed_lp)
            r_de = robust_risk_difference(prior_t, P1_t, P2_t, util_t, ambiguity="tv", radius=rho)
            r_ed = robust_risk_difference(prior_t, P2_t, P1_t, util_t, ambiguity="tv", radius=rho)
            ev = robust_evsi(prior_t, [P1_t, P2_t], util_t, ambiguity="tv", radius=rho)

            L_de, U_de = float(r_de["lower"]), float(r_de["upper"])
            L_ed, U_ed = float(r_ed["lower"]), float(r_ed["upper"])
            L_vd, U_vd = float(ev["lower"][0]), float(ev["upper"][0])
            L_ve, U_ve = float(ev["lower"][1]), float(ev["upper"][1])

            for name, val, lo, hi in (("W_de", Wde_lp, L_de, U_de), ("W_ed", Wed_lp, L_ed, U_ed),
                                      ("V_d", Vd_lp, L_vd, U_vd), ("V_e", Ve_lp, L_ve, U_ve)):
                tol = 1e-9 * max(1.0, abs(val))
                if val < lo - tol or val > hi + tol:
                    o2_fail = {"K": K, "seed": seed, "radius": rho, "field": name, "lp": val, "bracket": [lo, hi]}
                    return {}, o2_fail, o3_min_sum, non_opt

            L_gd, U_gd = max(0.0, L_de), max(0.0, U_de)
            L_ge, U_ge = max(0.0, L_ed), max(0.0, U_ed)
            reg_w = "d" if U_gd < L_ge else ("e" if U_ge < L_gd else None)
            abs_w = "d" if U_vd < L_ve else ("e" if U_ve < L_vd else None)

            if reg_w is not None and abs_w is not None:
                cls = "strict_diff" if reg_w != abs_w else "strict_agree"
            elif abs(Vd_lp - Ve_lp) <= 1e-12 or abs(max(0.0, Wde_lp) - max(0.0, Wed_lp)) <= 1e-12:
                cls = "tie"
            else:
                cls = "unresolved"

            rk = f"{rho:.1f}"
            per_rad[rk]["n"] += 1
            per_rad[rk][cls] += 1
            tot["n"] += 1
            tot[cls] += 1

    for d in [tot, *per_rad.values()]:
        for k in ("strict_diff", "strict_agree", "tie", "unresolved"):
            d[f"{k}_pct"] = 100.0 * d[k] / d["n"] if d["n"] else 0.0
    return {"total": tot, "per_radius": per_rad}, None, o3_min_sum, non_opt


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2522 = load_p2522()
    o1 = knot_oracle_rational()
    k3, o2_f3, o3_3, no3 = eval_family(p2522, 3, list(range(34400, 34450)))
    k4, o2_f4, o3_4, no4 = ({}, o2_f3, float("inf"), 0) if o2_f3 else eval_family(p2522, 4, list(range(34550, 34575)))

    o2_fail = o2_f3 or o2_f4
    o3_min = min(o3_3, o3_4)
    o2_pass = (o2_fail is None) and ((no3 + no4) == 0)
    o3_pass = o3_min >= -1e-12
    o_ok = o1["pass"] and o2_pass and o3_pass
    if not o_ok:
        decision = "FAIL"
    elif k3["total"]["strict_diff_pct"] >= 5.0:
        decision = "REGRET-RELEVANT"
    else:
        decision = "NOT-RELEVANT"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
            "torch": torch.__version__, "scipy": scipy.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "pool_size": 2, "equal_cost": True,
        "seeds": {"K3": "34400..34449", "K4": "34550..34574"}, "radii": RADII,
        "oracles": {"O1": o1, "O2": o2_pass, "O2_fail": o2_fail, "O2_non_optimal": no3 + no4,
                    "O3": o3_pass, "O3_min_sum": o3_min},
        "decision": decision, "K3": k3, "K4": k4,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1['pass']}({o1['max_lib_err']:.2e}) O2={o2_pass} O3={o3_pass}({o3_min:.2e}) "
          f"K3_diff={k3['total']['strict_diff']}/{k3['total']['n']}({k3['total']['strict_diff_pct']:.2f}%) "
          f"K4_diff={k4['total']['strict_diff']}/{k4['total']['n']}({k4['total']['strict_diff_pct']:.2f}%) "
          f"wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
