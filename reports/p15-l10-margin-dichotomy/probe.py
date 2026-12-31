"""P15 / L10 probe: §349 safeguarded weight dichotomy margin-informativeness on 77 F2/F4 fronts (#2582)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
SLACKS = (1e-3, 1e-4, 1e-6)


def load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def nondom_2d(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    uniq = sorted(set(pts), key=lambda p: (-p[0], -p[1]))
    out, best_y = [], -float("inf")
    for x, y in uniq:
        if y > best_y + 1e-15:
            out.append((x, y)); best_y = y
    return out


def delta_ext(ext_pts: list[tuple[float, float]], ret_pts: list[tuple[float, float]]) -> float:
    nd = nondom_2d(ret_pts)
    return max(min(max(0.0, z[0] - r[0], z[1] - r[1]) for r in nd) for z in ext_pts)


def run_dichotomy(pts: list[tuple[float, float]], ext_pts: list[tuple[float, float]], s: float, exact: bool = False):
    x0, x1 = ext_pts[0], ext_pts[-1]
    u0, u1 = x0[1], x1[0]
    returned = [x0, x1]
    queries = 2
    # Precompute directed L_inf distance from each image point to the extreme-vertex set.
    dist_e = [min(max(0.0, z[0] - p[0], z[1] - p[1]) for z in ext_pts) for p in pts] if not exact else None

    def query(t: float) -> tuple[tuple[float, float], float]:
        nonlocal queries
        queries += 1
        om = 1.0 - t
        vals = [t * p[0] + om * p[1] for p in pts]
        h_val = max(vals)
        if exact:
            ties = [i for i, v in enumerate(vals) if v >= h_val - 1e-12]
            bi = max(ties, key=(lambda i: (pts[i][1], pts[i][0])) if t == 1.0 else (lambda i: (pts[i][0], pts[i][1])))
            r = pts[bi]
            return r, vals[bi]
        elig = [i for i, v in enumerate(vals) if v >= h_val - s]
        if not elig:
            elig = [max(range(len(vals)), key=lambda i: vals[i])]
        bi = max(elig, key=lambda i: (dist_e[i], -i))
        r = pts[bi]
        return r, vals[bi] + s

    stack = [(0.0, u0, 1.0, u1, 0)]
    thr = 1e-12 if exact else 4.0 * s
    while stack:
        a, ua, b, ub, depth = stack.pop()
        if exact and depth >= 40:
            continue
        t = 0.5 * (a + b)
        rt, ut = query(t)
        returned.append(rt)
        la = a * rt[0] + (1.0 - a) * rt[1]
        lb = b * rt[0] + (1.0 - b) * rt[1]
        if max(ua - la, ub - lb) <= thr:
            continue
        stack.append((t, ut, b, ub, depth + 1))
        stack.append((a, ua, t, ut, depth + 1))
    return queries, delta_ext(ext_pts, returned)


def oracle_o3() -> dict:
    A, B, C = (Fraction(0), Fraction(6, 5)), (Fraction(1, 2), Fraction(121, 200)), (Fraction(1), Fraction(0))
    L = Fraction(6, 5)
    lam_B = (A[1] - C[1]) / ((C[0] - A[0]) + (A[1] - C[1]))
    gamma_B = (lam_B * B[0] + (1 - lam_B) * B[1]) - (lam_B * A[0] + (1 - lam_B) * A[1])
    s = Fraction(1, 10000)
    D = max(0, math.ceil(math.log2(float(L / s))))
    cap = 3 + 2 * (3 - 1) * D
    bound = min(L, 8 * L * s / gamma_B)
    # Exact dichotomy run on {A, B, C} in float64 with exact returns
    pts_f = [(float(A[0]), float(A[1])), (float(B[0]), float(B[1])), (float(C[0]), float(C[1]))]
    q_ex, d_ex = run_dichotomy(pts_f, pts_f, 0.0, exact=True)
    ok = (lam_B == Fraction(6, 11) and gamma_B == Fraction(1, 440) and D == 14
          and cap == 59 and bound == Fraction(264, 625) and d_ex == 0.0)
    return {"pass": ok, "lam_B": str(lam_B), "gamma_B": str(gamma_B), "D": D, "cap": cap,
            "bound": str(bound), "exact_run_Q": q_ex, "exact_run_delta_ext": d_ex}


def summarize(rs: list[dict]) -> dict:
    n = len(rs)
    fin = [r for r in rs if r["gamma_bar"] is not None]
    out: dict = {
        "count": n, "count_finite_gamma": len(fin), "count_inf_gamma": n - len(fin),
        "median_gamma_over_L": statistics.median(r["gamma_over_L"] for r in fin) if fin else None,
        "median_Q_D_s0": statistics.median(r["s0"]["Q_D"] for r in rs),
        "median_delta_ext_s0": statistics.median(r["s0"]["delta_ext"] for r in rs),
    }
    for s in SLACKS:
        ss = str(s)
        n_nt = sum(1 for r in rs if r["runs"][ss]["nontrivial"])
        bs = [r["runs"][ss]["B"] for r in rs]
        ds = [r["runs"][ss]["delta_ext"] for r in rs]
        qds = [r["runs"][ss]["Q_D"] for r in rs]
        caps = [r["runs"][ss]["cap"] for r in rs]
        qsc = [r["runs"][ss]["Q_S_cert"] for r in rs]
        rats = [r["runs"][ss]["delta_ext"] / r["runs"][ss]["B"] for r in rs if r["runs"][ss]["B"] > 0.0]
        out[ss] = {
            "frac_nontrivial": n_nt / n, "count_nontrivial": n_nt,
            "median_B": statistics.median(bs), "median_delta_ext": statistics.median(ds),
            "max_delta_over_B": max(rats) if rats else 0.0,
            "median_Q_D": statistics.median(qds), "median_cap": statistics.median(caps),
            "median_Q_S_cert": statistics.median(qsc),
        }
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2526 = load_mod("p2526_probe", "reports/p15-l10-local-exchange/probe.py")
    p2544 = load_mod("p2544_probe", "reports/p15-l10-sandwich-weights/probe.py")
    p2564_res = json.loads((ROOT / "reports/p15-l10-certified-sandwich/results.json").read_text(encoding="utf-8"))
    ref_map = {(r["family"], r["idx"], r["n"]): r for r in p2564_res["per_instance"]}
    o3 = oracle_o3()
    o1_fail, o2_fail, rows = None, None, []
    by_fam: dict[str, list[dict]] = {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}

    for fam, seed0, ns in (("F2", 7100, (4, 6)), ("F4", 7200, (5, 7))):
        for idx in range(50):
            open_ns = [n for n in ns if (fam, idx, n) in ref_map]
            if not open_ns:
                continue
            F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed0 + idx), dtype=torch.float64)
            for n in open_ns:
                objs = p2526.enum_nrun(F, n)
                x1_min, x2_min = float(objs[:, 0].min()), float(objs[:, 1].min())
                pts_t = objs - torch.tensor([x1_min, x2_min], dtype=torch.float64)
                L = max(float(pts_t[:, 0].max()), float(pts_t[:, 1].max()))
                env, _, _, _ = p2544.extreme_envelope(objs, p2526)
                ext_pts = [(d - x1_min, a - x2_min) for d, a, _ in env]
                pts = [(float(p[0]), float(p[1])) for p in pts_t]
                m = len(ext_pts)
                gammas = []
                for k in range(1, m - 1):
                    p0, pz, p1 = ext_pts[k - 1], ext_pts[k], ext_pts[k + 1]
                    lam_z = (p0[1] - p1[1]) / ((p1[0] - p0[0]) + (p0[1] - p1[1]))
                    g_z = (lam_z * pz[0] + (1.0 - lam_z) * pz[1]) - (lam_z * p0[0] + (1.0 - lam_z) * p0[1])
                    gammas.append(g_z)
                g_bar = min(gammas) if gammas else None

                q0, d0 = run_dichotomy(pts, ext_pts, 0.0, exact=True)
                runs = {}
                ref_q = ref_map[(fam, idx, n)]["S"]["Q_cert"]
                for s in SLACKS:
                    ss = str(s)
                    qd, de = run_dichotomy(pts, ext_pts, s, exact=False)
                    D = max(0, math.ceil(math.log2(L / s))) if L > 0.0 else 0
                    cap = 3 + 2 * (m - 1) * D
                    B = 0.0 if g_bar is None else min(L, 8.0 * L * s / g_bar)
                    nt = True if g_bar is None else (s < g_bar / 8.0)
                    if g_bar is not None and de > B + 1e-12 and o1_fail is None:
                        o1_fail = {"family": fam, "idx": idx, "n": n, "s": s, "delta_ext": de, "B": B}
                    if qd > cap and o2_fail is None:
                        o2_fail = {"family": fam, "idx": idx, "n": n, "s": s, "Q_D": qd, "cap": cap}
                    runs[ss] = {"Q_D": qd, "cap": cap, "delta_ext": de, "B": B, "nontrivial": nt, "Q_S_cert": ref_q[ss]}
                row = {"family": fam, "idx": idx, "n": n, "m": m, "L": L, "gamma_bar": g_bar,
                       "gamma_over_L": None if g_bar is None else g_bar / L, "s0": {"Q_D": q0, "delta_ext": d0}, "runs": runs}
                rows.append(row); by_fam[f"{fam}_n{n}"].append(row)

    comb = summarize(rows)
    fams = {k: summarize(v) for k, v in by_fam.items()}
    # Smallest s where >= 50% of all 77 instances are non-trivial (s < gamma_bar / 8): median(gamma_bar / 8)
    g8_sorted = sorted(float("inf") if r["gamma_bar"] is None else r["gamma_bar"] / 8.0 for r in rows)
    s_half = g8_sorted[len(rows) // 2]  # 39th smallest of 77 -> >= 39/77 (50.6%) have gamma_bar/8 >= s_half
    o_ok = (o1_fail is None) and (o2_fail is None) and o3["pass"]
    s1e4 = comb["0.0001"]
    decision = "FAIL" if not o_ok else ("MARGIN-INFORMATIVE" if (s1e4["frac_nontrivial"] >= 0.5 and s1e4["median_B"] <= 1e-2) else "MARGIN-VACUOUS")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2_fail is None, "O2_fail": o2_fail, "O3": o3},
        "s_threshold_50pct_nontrivial": s_half, "decision": decision,
        "combined": comb, "by_family": fams, "per_instance": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} n={len(rows)} s1e4_nt={s1e4['frac_nontrivial']:.3f} med_B={s1e4['median_B']:.4e} s_50pct={s_half:.4e} O1={o1_fail is None} O2={o2_fail is None} O3={o3['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
