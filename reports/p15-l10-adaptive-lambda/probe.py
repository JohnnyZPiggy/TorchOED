"""P15 / L10 research probe: adaptive lambda (normal insertion) vs uniform Lambda for §271(c)."""
from __future__ import annotations

import json, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.compound import compound_design, integer_front_bound, round_compound_design

QS = (5, 7, 11, 17)


def compositions(m: int, n: int):
    if m == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in compositions(m - 1, n - i):
            yield (i,) + rest


def enum_nrun(F: torch.Tensor, n: int) -> torch.Tensor:
    m, p = F.shape
    ws = torch.tensor(list(compositions(m, n)), dtype=torch.float64) / float(n)
    M = torch.einsum("bm,mp,mq->bpq", ws, F, F)
    M = 0.5 * (M + M.transpose(-1, -2))
    M_ok = M[torch.linalg.eigvalsh(M)[:, 0] > 1e-12]
    if M_ok.shape[0] == 0:
        return torch.empty((0, 2), dtype=torch.float64)
    ell_d = torch.linalg.slogdet(M_ok).logabsdet / float(p)
    ell_a = -torch.linalg.inv(M_ok).diagonal(dim1=-2, dim2=-1).sum(-1).log()
    return torch.stack([ell_d, ell_a], dim=1)


def cell_values(pts: torch.Tensor, lams: list[float], ups: list[float]) -> list[float]:
    nd = [(float(pts[i, 0]), float(pts[i, 1])) for i in range(pts.shape[0])]
    K = len(nd)
    out = []
    for j in range(K + 1):
        r1 = float("-inf") if j == 0 else nd[j - 1][0]
        r2 = float("-inf") if j == K else nd[j][1]
        c_j = min(
            u - (0.0 if l1 == 0.0 else (float("-inf") if j == 0 else l1 * r1))
            - (0.0 if l1 == 1.0 else (float("-inf") if j == K else (1.0 - l1) * r2))
            for l1, u in zip(lams, ups)
        )
        out.append(c_j)
    return out


def covering_gap(objs: torch.Tensor, r_t: torch.Tensor) -> float:
    return float(torch.clamp(objs[:, None, :] - r_t[None, :, :], min=0.0).amax(dim=-1).amin(dim=-1).max())


def eval_scheme_point(objs: torch.Tensor, lams: list[float], ups: list[float], r_list: list[torch.Tensor]):
    l_t = torch.tensor(lams, dtype=torch.float64)
    u_t = torch.tensor(ups, dtype=torch.float64)
    r_t = torch.stack(r_list, dim=0)
    ib = integer_front_bound(r_t, l_t, u_t)
    delta = float(ib["delta"])
    delta_true = covering_gap(objs, r_t)
    return delta, delta_true, ib["points"]


def run_instance(F: torch.Tensor, ns: tuple[int, int]):
    cache: dict[float, tuple[dict, float]] = {}

    def solve_at(l1: float):
        if l1 not in cache:
            s = compound_design(F, (l1, 1.0 - l1, 0.0), tol=1e-10)
            u = l1 * float(s["objectives"][0]) + (1.0 - l1) * float(s["objectives"][1]) + float(s["gap"])
            cache[l1] = (s, u)
        return cache[l1]

    def round_at(l1: float, n: int) -> torch.Tensor:
        s, _ = solve_at(l1)
        return round_compound_design(F, s["weights"], n, (l1, 1.0 - l1, 0.0), float(s["gap"]))["objectives"][:2]

    per_n = {}
    for n in ns:
        objs = enum_nrun(F, n)
        uni, adp, o3_max_err = {}, {}, 0.0
        for Q in QS:
            lams = torch.linspace(0.0, 1.0, Q, dtype=torch.float64).tolist()
            ups = [solve_at(l1)[1] for l1 in lams]
            r_list = [round_at(l1, n) for l1 in lams]
            d, dt, _ = eval_scheme_point(objs, lams, ups, r_list)
            uni[Q] = {"delta": d, "delta_true": dt}

        # Adaptive NISE-type normal insertion from {0, 0.5, 1}
        a_lams = [0.0, 0.5, 1.0]
        a_ups = [solve_at(l1)[1] for l1 in a_lams]
        a_r = [round_at(l1, n) for l1 in a_lams]
        while True:
            d, dt, pts = eval_scheme_point(objs, a_lams, a_ups, a_r)
            c_vals = cell_values(pts, a_lams, a_ups)
            c_max = max(c_vals)
            o3_max_err = max(o3_max_err, abs(max(0.0, c_max) - d))
            q_cur = len(a_lams)
            if q_cur in QS:
                adp[q_cur] = {"delta": d, "delta_true": dt}
            if q_cur == max(QS):
                break
            j_star = max(range(len(c_vals)), key=lambda j: c_vals[j])
            K = int(pts.shape[0])
            new_l1 = None
            if 1 <= j_star <= K - 1:
                dy = float(pts[j_star - 1, 1] - pts[j_star, 1])
                dx = float(pts[j_star, 0] - pts[j_star - 1, 0])
                if dy + dx > 0.0:
                    cand = dy / (dy + dx)
                    if all(abs(cand - x) >= 1e-9 for x in a_lams):
                        new_l1 = cand
            if new_l1 is None:
                gaps = [(a_lams[i + 1] - a_lams[i], i) for i in range(len(a_lams) - 1)]
                _, best_i = max(gaps)
                new_l1 = 0.5 * (a_lams[best_i] + a_lams[best_i + 1])
            pos = sum(1 for x in a_lams if x < new_l1)
            a_lams.insert(pos, new_l1)
            a_ups.insert(pos, solve_at(new_l1)[1])
            a_r.insert(pos, round_at(new_l1, n))

        per_n[n] = {"uniform": uni, "adaptive": adp, "o3_max_err": o3_max_err, "open": uni[11]["delta_true"] > 1e-9}
    return per_n


def summarize(rows: list[dict]) -> dict:
    out = {}
    for scheme in ("uniform", "adaptive"):
        out[scheme] = {}
        for Q in QS:
            ds = [r[scheme][Q]["delta"] for r in rows]
            dts = [r[scheme][Q]["delta_true"] for r in rows]
            diffs = [r[scheme][Q]["delta"] - r[scheme][Q]["delta_true"] for r in rows]
            out[scheme][str(Q)] = {
                "median_delta": statistics.median(ds),
                "median_delta_true": statistics.median(dts),
                "median_delta_minus_delta_true": statistics.median(diffs),
            }
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    prev = json.loads(Path("reports/p15-l10-integer-headroom/results.json").read_text(encoding="utf-8"))
    by_fam: dict[str, list[dict]] = {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}
    for fam, seed0, ns in (("F2", 7100, (4, 6)), ("F4", 7200, (5, 7))):
        for i in range(50):
            F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed0 + i), dtype=torch.float64)
            res = run_instance(F, ns)
            for n in ns:
                by_fam[f"{fam}_n{n}"].append({"idx": i, **res[n]})

    all_rows = [r for rows in by_fam.values() for r in rows]
    open_rows = [r for r in all_rows if r["open"]]

    # O1: delta(Q) >= delta_true(Q) - 1e-12 for every instance, scheme and Q
    o1_min_slack, o1_viols = float("inf"), 0
    for r in all_rows:
        for scheme in ("uniform", "adaptive"):
            for Q in QS:
                slack = r[scheme][Q]["delta"] - r[scheme][Q]["delta_true"]
                o1_min_slack = min(o1_min_slack, slack)
                o1_viols += int(slack < -1e-12)

    # O2: uniform(11) matches headroom probe's open_count, median_delta, median_delta_true
    o2_max_err = max(
        abs(statistics.median(r["uniform"][11]["delta"] for r in all_rows) - prev["combined_F2_F4"]["median_delta"]),
        abs(statistics.median(r["uniform"][11]["delta_true"] for r in all_rows) - prev["combined_F2_F4"]["median_delta_true"]),
    )
    o2_open_match = len(open_rows) == prev["combined_F2_F4"]["open_count"]
    for k, rows in by_fam.items():
        p = prev["by_family"][k]
        o2_open_match = o2_open_match and (sum(1 for r in rows if r["open"]) == p["open_count"])
        o2_max_err = max(
            o2_max_err,
            abs(statistics.median(r["uniform"][11]["delta"] for r in rows) - p["median_delta"]),
            abs(statistics.median(r["uniform"][11]["delta_true"] for r in rows) - p["median_delta_true"]),
        )
    o3_max_err = max(r["o3_max_err"] for r in all_rows)

    open_overall = summarize(open_rows)
    open_by_fam = {k: {"open_count": sum(1 for r in rows if r["open"]), **summarize([r for r in rows if r["open"]])}
                   for k, rows in by_fam.items()}
    u17_med = open_overall["uniform"]["17"]["median_delta"]
    smallest_adp_q = next((Q for Q in QS if open_overall["adaptive"][str(Q)]["median_delta"] <= u17_med), None)

    u11, a11 = open_overall["uniform"]["11"], open_overall["adaptive"]["11"]
    if o1_viols > 0:
        decision = "FAIL"
    elif a11["median_delta"] <= 0.75 * u11["median_delta"] and a11["median_delta_true"] <= u11["median_delta_true"]:
        decision = "GO"
    else:
        decision = "NO-GO"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host,
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"F2": "7100..7149", "F4": "7200..7249"},
        "open_count": len(open_rows),
        "oracles": {
            "O1_violations": o1_viols, "O1_min_slack": o1_min_slack, "O1": o1_viols == 0,
            "O2_max_err": o2_max_err, "O2_open_match": o2_open_match, "O2": o2_open_match and o2_max_err <= 1e-12,
            "O3_max_err": o3_max_err, "O3": o3_max_err <= 1e-12,
        },
        "decision": decision,
        "ratio_adaptive11_to_uniform11_delta": a11["median_delta"] / u11["median_delta"],
        "smallest_adaptive_Q_le_uniform17": smallest_adp_q,
        "open_overall": open_overall,
        "open_by_family": open_by_fam,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} open={len(open_rows)} a11/u11={out['ratio_adaptive11_to_uniform11_delta']:.4f} "
          f"q_le_u17={smallest_adp_q} o1={o1_viols} o2={o2_max_err:.2e} o3={o3_max_err:.2e} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
