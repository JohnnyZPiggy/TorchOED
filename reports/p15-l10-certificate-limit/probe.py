"""P15 / L10 research probe: relaxation vs finite-Lambda vs hull-edge certificate limit (#2530)."""
from __future__ import annotations

import importlib.util, json, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.compound import compound_design, integer_front_bound

ROOT = Path(__file__).resolve().parents[2]
LAMS_5 = torch.linspace(0.0, 1.0, 321, dtype=torch.float64)
LAMS_0 = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)


def load_p2526():
    path = ROOT / "reports/p15-l10-local-exchange/probe.py"
    spec = importlib.util.spec_from_file_location("p2526_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extreme_hull_edge_gap(objs: torch.Tensor, p2526) -> tuple[float, int]:
    nd = p2526.nondominated_front(objs)
    sup_idx = p2526.supported_indices(nd, 1e-12)
    pts = [(float(objs[j, 0]), float(objs[j, 1])) for j in sup_idx]
    verts: list[tuple[float, float]] = []
    for pt in pts:
        while len(verts) >= 2:
            a, b, c = verts[-2], verts[-1], pt
            if a[0] - c[0] <= 1e-15 or ((b[0] - c[0]) / (a[0] - c[0])) * a[1] + (1.0 - (b[0] - c[0]) / (a[0] - c[0])) * c[1] >= b[1] - 1e-12:
                verts.pop()
            else:
                break
        verts.append(pt)
    if len(verts) <= 1:
        return 0.0, len(verts)
    ts = torch.linspace(0.0, 1.0, 1001, dtype=torch.float64)[:, None]
    best = 0.0
    for a, b in zip(verts[:-1], verts[1:]):
        za = torch.tensor(a, dtype=torch.float64)
        zb = torch.tensor(b, dtype=torch.float64)
        z = (1.0 - ts) * za + ts * zb
        ga = torch.clamp(z - za, min=0.0).amax(dim=-1)
        gb = torch.clamp(z - zb, min=0.0).amax(dim=-1)
        best = max(best, float(torch.minimum(ga, gb).max()))
    return best, len(verts)


def summarize(rows: list[dict]) -> dict:
    out: dict = {"count": len(rows)}
    for key in ("delta_a", "delta_b", "delta_hull", "delta_true_O_0", "delta_true_O_5"):
        out[f"median_{key}"] = statistics.median(r[key] for r in rows)
    for k in range(6):
        out[f"median_delta_c_{k}"] = statistics.median(r["delta_c"][k] for r in rows)
    out["median_relax_term"] = statistics.median(r["delta_a"] - r["delta_b"] for r in rows)
    out["median_grid_term"] = statistics.median(r["delta_b"] - r["delta_c"][5] for r in rows)
    out["median_residual"] = statistics.median(r["delta_c"][5] - r["delta_true_O_5"] for r in rows)
    out["at_hull_limit_count"] = sum(1 for r in rows if r["delta_c"][5] <= r["delta_hull"] + 1e-6)
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2526 = load_p2526()
    ref = json.loads((ROOT / "reports/p15-l10-local-exchange/results.json").read_text(encoding="utf-8"))
    ref_map = {(r["family"], r["idx"], r["n"]): r["delta_O"] for r in ref["per_instance"]}
    by_fam: dict[str, list[dict]] = {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}
    rows: list[dict] = []

    o1_min_slack = float("inf")
    o2_max_err = 0.0
    o3_max_viol = 0.0
    o4_min_slack = float("inf")
    o1_fail, o3_fail, o4_fail = None, None, None

    for fam, seed0, ns in (("F2", 7100, (4, 6)), ("F4", 7200, (5, 7))):
        for i in range(50):
            open_ns = [n for n in ns if (fam, i, n) in ref_map]
            if not open_ns:
                continue
            F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed0 + i), dtype=torch.float64)
            sols = [compound_design(F, (float(l1), 1.0 - float(l1), 0.0), tol=1e-10) for l1 in LAMS_0]
            u_cont = torch.tensor(
                [float(l1) * float(s["objectives"][0]) + (1.0 - float(l1)) * float(s["objectives"][1]) + float(s["gap"])
                 for l1, s in zip(LAMS_0, sols)], dtype=torch.float64,
            )
            for n in open_ns:
                objs = p2526.enum_nrun(F, n)
                rO_5_list, u_int_5_list = [], []
                for l1_t in LAMS_5:
                    l1 = float(l1_t)
                    phis = l1 * objs[:, 0] + (1.0 - l1) * objs[:, 1]
                    best_i, _, _ = p2526.pick_nondominated_opt(objs, phis, l1)
                    rO_5_list.append(objs[best_i])
                    u_int_5_list.append(float(phis.max().item()))
                rO_5 = torch.stack(rO_5_list)
                u_int_5 = torch.tensor(u_int_5_list, dtype=torch.float64)

                delta_c, dt_c = [], []
                for k in range(6):
                    step = 1 << (5 - k)
                    lams_k = LAMS_5[::step]
                    rO_k, u_int_k = rO_5[::step], u_int_5[::step]
                    dc = float(integer_front_bound(rO_k, lams_k, u_int_k)["delta"])
                    dt = p2526.covering_gap(objs, rO_k)
                    delta_c.append(dc)
                    dt_c.append(dt)

                delta_a = float(integer_front_bound(rO_5[::32], LAMS_0, u_cont)["delta"])
                delta_b = delta_c[0]
                delta_hull, n_verts = extreme_hull_edge_gap(objs, p2526)

                slacks = [delta_a - dt_c[0], delta_b - dt_c[0]] + [delta_c[k] - dt_c[k] for k in range(6)]
                ms = min(slacks)
                if ms < o1_min_slack:
                    o1_min_slack = ms
                if ms < -1e-12 and o1_fail is None:
                    o1_fail = {"family": fam, "idx": i, "n": n, "slack": ms}

                err = abs(delta_a - ref_map[(fam, i, n)])
                if err > o2_max_err:
                    o2_max_err = err

                mviols = [delta_b - delta_a] + [delta_c[k + 1] - delta_c[k] for k in range(5)]
                mv = max(mviols)
                if mv > o3_max_viol:
                    o3_max_viol = mv
                if mv > 1e-12 and o3_fail is None:
                    o3_fail = {"family": fam, "idx": i, "n": n, "viol": mv}

                hs = delta_c[5] - delta_hull
                if hs < o4_min_slack:
                    o4_min_slack = hs
                if hs < -1e-6 and o4_fail is None:
                    o4_fail = {"family": fam, "idx": i, "n": n, "slack": hs}

                row = {
                    "family": fam, "idx": i, "n": n, "delta_a": delta_a, "delta_b": delta_b,
                    "delta_c": delta_c, "delta_hull": delta_hull, "n_extreme_verts": n_verts,
                    "delta_true_O_0": dt_c[0], "delta_true_O_5": dt_c[5],
                }
                rows.append(row)
                by_fam[f"{fam}_n{n}"].append(row)

    comb = summarize(rows)
    o1_pass = o1_min_slack >= -1e-12
    o2_pass = (len(rows) == len(ref_map)) and (o2_max_err <= 1e-9)
    o3_pass = o3_max_viol <= 1e-12
    o4_pass = o4_min_slack >= -1e-6
    ratio = comb["median_delta_c_5"] / comb["median_delta_true_O_5"] if comb["median_delta_true_O_5"] > 0 else float("inf")
    if not (o1_pass and o3_pass and o4_pass):
        decision = "FAIL"
    elif comb["median_delta_c_5"] >= 5.0 * comb["median_delta_true_O_5"]:
        decision = "CERTIFICATE-LIMITED"
    else:
        decision = "RELAXATION/GRID-LIMITED"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"F2": "7100..7149", "F4": "7200..7249"},
        "oracles": {
            "O1": o1_pass, "O1_min_slack": o1_min_slack, "O1_first_fail": o1_fail,
            "O2": o2_pass, "O2_count": len(rows), "O2_expected_count": len(ref_map), "O2_max_err": o2_max_err,
            "O3": o3_pass, "O3_max_viol": o3_max_viol, "O3_first_fail": o3_fail,
            "O4": o4_pass, "O4_min_slack": o4_min_slack, "O4_first_fail": o4_fail,
        },
        "decision": decision, "ratio_c5_to_true5": ratio,
        "combined": comb, "by_family": {k: summarize(v) for k, v in by_fam.items()}, "per_instance": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} ratio={ratio:.2f} O1={o1_pass} O2={o2_pass}({o2_max_err:.2e}) "
          f"O3={o3_pass} O4={o4_pass}({o4_min_slack:.2e}) wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
