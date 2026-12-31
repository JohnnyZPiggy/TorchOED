"""P15 / L10 research probe: certified vs retrospective solve counts (#2564)."""
from __future__ import annotations

import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torchoed.solvers.compound import integer_front_bound, sandwich_front_bound

ROOT = Path(__file__).resolve().parents[2]
TAUS, Q_MAX = (1e-3, 1e-4, 1e-6), 321


def load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eval_e_ab(lams: list[float], ups: list[float], zs: list[tuple[float, float]]) -> float:
    best = 0.0
    for i in range(len(lams) - 1):
        a, ua, (za1, za2) = lams[i], ups[i], zs[i]
        b, ub, (zb1, zb2) = lams[i + 1], ups[i + 1], zs[i + 1]
        ga, gb = za1 - za2, zb1 - zb2
        ts = (zb2 - za2) / (ga - gb) if ga != gb else a
        for t in ((a, b, ts) if a < ts < b else (a, b)):
            hu = ua + (ub - ua) * (t - a) / (b - a)
            lo = max(t * za1 + (1.0 - t) * za2, t * zb1 + (1.0 - t) * zb2)
            if hu - lo > best:
                best = hu - lo
    return best


def summarize(rs: list[dict]) -> dict:
    n = len(rs)
    out: dict = {"count": n, "median_V": statistics.median(r["V"] for r in rs)}
    for tau in TAUS:
        ts = str(tau)
        qs_c = [r["S"]["Q_cert"][ts] for r in rs]
        qu_c = [r["U"]["Q_cert"][ts] for r in rs]
        qs_r = [r["S"]["Q_retro"][ts] for r in rs]
        qu_r = [r["U"]["Q_retro"][ts] for r in rs]
        rats = [u / s for u, s in zip(qu_c, qs_c)]
        ov_s = [c - r for c, r in zip(qs_c, qs_r)]
        ov_u = [c - r for c, r in zip(qu_c, qu_r)]
        n_g0 = sum(1 for r in rs if r["S"]["gap"][ts] == 0.0)
        n_2v = sum(1 for r in rs if r["S"]["Q_cert"][ts] == 2 * r["V"] - 1)
        n_both = sum(1 for r in rs if r["S"]["gap"][ts] == 0.0 and r["S"]["Q_cert"][ts] == 2 * r["V"] - 1)
        out[ts] = {
            "med_Q_S_cert": statistics.median(qs_c),
            "med_Q_U_cert": statistics.median(qu_c),
            "med_Q_S_retro": statistics.median(qs_r),
            "med_Q_U_retro": statistics.median(qu_r),
            "med_ratio_US_cert": statistics.median(rats),
            "min_ratio_US_cert": min(rats),
            "med_overhead_S": statistics.median(ov_s),
            "med_overhead_U": statistics.median(ov_u),
            "frac_S_gap0": n_g0 / n,
            "frac_S_2V_minus_1": n_2v / n,
            "frac_S_gap0_and_2V_minus_1": n_both / n,
            "count_S_gap0_and_2V_minus_1": n_both,
        }
    return out


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    p2526 = load_mod("p2526_probe", "reports/p15-l10-local-exchange/probe.py")
    p2544 = load_mod("p2544_probe", "reports/p15-l10-sandwich-weights/probe.py")
    ref_data = json.loads((ROOT / "reports/p15-l10-sandwich-weights/results.json").read_text(encoding="utf-8"))
    ref_map = {(r["family"], r["idx"], r["n"]): r for r in ref_data["per_instance"]}
    o1_err, o2_ex = 0.0, -float("inf")
    rows: list[dict] = []
    by_fam: dict[str, list[dict]] = {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}
    for fam, seed0, ns in (("F2", 7100, (4, 6)), ("F4", 7200, (5, 7))):
        for idx in range(50):
            open_ns = [n for n in ns if (fam, idx, n) in ref_map]
            if not open_ns:
                continue
            F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed0 + idx), dtype=torch.float64)
            for n in open_ns:
                objs = p2526.enum_nrun(F, n)
                nd_list = p2526.nondominated_front(objs)
                env, _, kt, hk = p2544.extreme_envelope(objs, p2526)
                ref = ref_map[(fam, idx, n)]
                cache: dict[float, tuple[float, tuple[float, float]]] = {}

                def solve_t(t: float) -> tuple[float, tuple[float, float]]:
                    if t not in cache:
                        om = 1.0 - t
                        phis = [t * d + om * a for d, a, _ in nd_list]
                        pmax = max(phis)
                        ties = [k for k, v in enumerate(phis) if v >= pmax - 1e-12]
                        bk = max(
                            ties,
                            key=(lambda k: (nd_list[k][1], nd_list[k][0])) if t == 1.0
                            else (lambda k: (nd_list[k][0], nd_list[k][1])),
                        )
                        cache[t] = (pmax, (nd_list[bk][0], nd_list[bk][1]))
                    return cache[t]

                def oracle(t: float) -> tuple[float, torch.Tensor]:
                    u, z = solve_t(t)
                    return u, torch.tensor(z, dtype=torch.float64)

                s_q, s_gap, s_del, s_disc = {}, {}, {}, {}
                for tau in TAUS:
                    ts = str(tau)
                    res = sandwich_front_bound(oracle, max_queries=Q_MAX, tol=tau)
                    lams_s = res["lambdas"].tolist()
                    ups_s = res["uppers"].tolist()
                    pts_s = [(float(p[0]), float(p[1])) for p in res["points"]]
                    gap_lib = float(res["gap"])
                    o1_err = max(o1_err, abs(eval_e_ab(lams_s, ups_s, pts_s) - gap_lib))
                    d_cont = float(integer_front_bound(res["points"], kt, hk)["delta"])
                    disc = float(res["delta"]) - d_cont
                    o2_ex = max(o2_ex, disc - gap_lib)
                    s_q[ts], s_gap[ts], s_del[ts], s_disc[ts] = int(res["queries"]), gap_lib, float(res["delta"]), disc

                u_q, u_gap, u_del, u_disc = {}, {}, {}, {}
                for Q in range(2, Q_MAX + 1):
                    lams_u = torch.linspace(0.0, 1.0, Q, dtype=torch.float64).tolist()
                    vals = [solve_t(t) for t in lams_u]
                    ups_u, zs_u = [v[0] for v in vals], [v[1] for v in vals]
                    g_u = eval_e_ab(lams_u, ups_u, zs_u)
                    hit = [str(tau) for tau in TAUS if str(tau) not in u_q and (g_u <= tau or Q == Q_MAX)]
                    if hit:
                        pts_u = torch.tensor(zs_u, dtype=torch.float64)
                        d_q = float(integer_front_bound(pts_u, torch.tensor(lams_u, dtype=torch.float64), torch.tensor(ups_u, dtype=torch.float64))["delta"])
                        d_cont = float(integer_front_bound(pts_u, kt, hk)["delta"])
                        disc = d_q - d_cont
                        o2_ex = max(o2_ex, disc - g_u)
                        for ts in hit:
                            u_q[ts], u_gap[ts], u_del[ts], u_disc[ts] = Q, g_u, d_q, disc
                    if len(u_q) == len(TAUS):
                        break

                row = {
                    "family": fam, "idx": idx, "n": n, "V": len(env),
                    "S": {"Q_cert": s_q, "Q_retro": ref["rules"]["S"]["Q_tau"], "gap": s_gap, "delta": s_del, "disc": s_disc},
                    "U": {"Q_cert": u_q, "Q_retro": ref["rules"]["U"]["Q_tau"], "gap": u_gap, "delta": u_del, "disc": u_disc},
                }
                rows.append(row)
                by_fam[f"{fam}_n{n}"].append(row)

    comb = summarize(rows)
    ref_comb = ref_data["combined"]
    o1p = len(rows) == 77 and o1_err <= 1e-12
    o2p = o2_ex <= 1e-12
    o3p = (
        comb["0.0001"]["med_Q_S_retro"] == 4.0
        and comb["0.0001"]["med_Q_U_retro"] == 19.0
        and all(comb[str(t)][f"med_Q_{r}_retro"] == ref_comb[f"med_Q_{r}_{t}"] for r in ("S", "U") for t in TAUS)
    )
    cond_a = comb["0.0001"]["med_ratio_US_cert"] >= 2.0
    cond_b = comb["0.0001"]["med_overhead_S"] <= 2.0
    all_ok = o1p and o2p and o3p
    decision = "CERTIFIED-GO" if (all_ok and cond_a and cond_b) else ("CERTIFIED-NO-GO" if all_ok else "FAIL")
    out = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "host": {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__},
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"F2": "7100..7149", "F4": "7200..7249"},
        "retro_source": "reports/p15-l10-sandwich-weights/results.json",
        "oracles": {"O1": o1p, "O1_max_err": o1_err, "O2": o2p, "O2_max_disc_minus_gap": o2_ex, "O3": o3p},
        "criteria": {"a_ratio_ge_2": cond_a, "b_overhead_S_le_2": cond_b},
        "decision": decision,
        "combined": comb,
        "by_family": {k: summarize(v) for k, v in by_fam.items()},
        "per_instance": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    c4 = comb["0.0001"]
    print(f"Done decision={decision} med_Q_S={c4['med_Q_S_cert']} med_Q_U={c4['med_Q_U_cert']} ratio={c4['med_ratio_US_cert']:.3f} ov_S={c4['med_overhead_S']} O1={o1p}({o1_err:.2e}) O2={o2p}({o2_ex:.2e}) O3={o3p} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
