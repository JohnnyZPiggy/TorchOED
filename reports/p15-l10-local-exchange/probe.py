"""P15 / L10 research probe: 1-exchange local search on rounded n-run designs vs per-lambda integer optima (#2518)."""
from __future__ import annotations

import json, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.compound import compound_design, integer_front_bound, round_compound_design

ROOT = Path(__file__).resolve().parents[2]
LAMS = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)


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


def obj_from_counts(F: torch.Tensor, counts: list[int], n: int) -> torch.Tensor | None:
    w = torch.tensor(counts, dtype=torch.float64) / float(n)
    M = F.T @ (w.unsqueeze(1) * F)
    M = 0.5 * (M + M.T)
    if float(torch.linalg.eigvalsh(M)[0]) <= 1e-12:
        return None
    ell_d = float(torch.linalg.slogdet(M).logabsdet) / float(F.shape[1])
    ell_a = -float(torch.linalg.inv(M).diagonal().sum().log())
    return torch.tensor([ell_d, ell_a], dtype=torch.float64)


def one_exchange(F: torch.Tensor, counts0: list[int], n: int, l1: float):
    counts = list(counts0)
    cur_obj = obj_from_counts(F, counts, n)
    cur_phi = l1 * float(cur_obj[0]) + (1.0 - l1) * float(cur_obj[1])
    m, moves = len(counts), 0
    while True:
        best_phi, best_move, best_obj = cur_phi, None, cur_obj
        for i in range(m):
            if counts[i] <= 0:
                continue
            for j in range(m):
                if j == i:
                    continue
                cand = list(counts)
                cand[i] -= 1
                cand[j] += 1
                ob = obj_from_counts(F, cand, n)
                if ob is None:
                    continue
                phi = l1 * float(ob[0]) + (1.0 - l1) * float(ob[1])
                if phi > best_phi + 1e-12:
                    best_phi, best_move, best_obj = phi, (i, j), ob
        if best_move is None:
            break
        counts[best_move[0]] -= 1
        counts[best_move[1]] += 1
        cur_phi, cur_obj = best_phi, best_obj
        moves += 1
    return cur_obj, cur_phi, moves


def covering_gap(objs: torch.Tensor, r_t: torch.Tensor) -> float:
    return float(torch.clamp(objs[:, None, :] - r_t[None, :, :], min=0.0).amax(dim=-1).amin(dim=-1).max())


def supported_subset(objs: torch.Tensor) -> torch.Tensor:
    pts = sorted({(round(float(objs[i, 0]), 12), round(float(objs[i, 1]), 12), i) for i in range(objs.shape[0])},
                 key=lambda t: (-t[0], -t[1]))
    nd = []
    best_a = -float("inf")
    for _, _, idx in pts:
        d, a = float(objs[idx, 0]), float(objs[idx, 1])
        if a > best_a + 1e-12:
            nd.append((d, a, idx))
            best_a = a
    hull: list[tuple[float, float, int]] = []
    for pt in nd:
        while len(hull) >= 2:
            A, B, C = hull[-2], hull[-1], pt
            if A[0] - C[0] <= 1e-15:
                hull.pop()
                continue
            t = (B[0] - C[0]) / (A[0] - C[0])
            if t * A[1] + (1.0 - t) * C[1] > B[1] + 1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)
    return objs[torch.tensor([h[2] for h in hull], dtype=torch.int64)]


def summarize(rows: list[dict]) -> dict:
    out = {"count": len(rows)}
    for s in ("R", "X", "O"):
        out[f"median_delta_{s}"] = statistics.median(r[f"delta_{s}"] for r in rows)
        out[f"median_delta_true_{s}"] = statistics.median(r[f"delta_true_{s}"] for r in rows)
        out[f"median_gap_{s}"] = statistics.median(r[f"delta_{s}"] - r[f"delta_true_{s}"] for r in rows)
    out["median_delta_true_sup"] = statistics.median(r["delta_true_sup"] for r in rows)
    out["mean_moves"] = statistics.mean(r["total_moves"] for r in rows)
    out["frac_X_reaches_O_all_lam"] = sum(1 for r in rows if r["x_reaches_o_all"]) / len(rows)
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    hr = json.loads((ROOT / "reports/p15-l10-integer-headroom/results.json").read_text(encoding="utf-8"))
    open_rows, by_fam = [], {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}
    all_r_d, all_r_dt = [], []
    o1_min_slack, o3_max_viol, o3_u_err = float("inf"), 0.0, 0.0

    for fam, seed0, ns in (("F2", 7100, (4, 6)), ("F4", 7200, (5, 7))):
        for i in range(50):
            F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed0 + i), dtype=torch.float64)
            sols = [compound_design(F, (float(l1), 1.0 - float(l1), 0.0), tol=1e-10) for l1 in LAMS]
            ups = torch.tensor(
                [float(l1) * float(s["objectives"][0]) + (1.0 - float(l1)) * float(s["objectives"][1]) + float(s["gap"])
                 for l1, s in zip(LAMS, sols)],
                dtype=torch.float64,
            )
            for n in ns:
                objs = enum_nrun(F, n)
                rR_list, rX_list, rO_list = [], [], []
                tot_moves, all_reach = 0, True
                for l1_t, s in zip(LAMS, sols):
                    l1 = float(l1_t)
                    rd = round_compound_design(F, s["weights"], n, (l1, 1.0 - l1, 0.0), float(s["gap"]))
                    ob_R = rd["objectives"][:2]
                    phi_R = l1 * float(ob_R[0]) + (1.0 - l1) * float(ob_R[1])
                    counts_R = [int(x) for x in rd["counts"].tolist()]
                    ob_X, phi_X, mv = one_exchange(F, counts_R, n, l1)
                    tot_moves += mv
                    phis_all = l1 * objs[:, 0] + (1.0 - l1) * objs[:, 1]
                    best_i = int(torch.argmax(phis_all).item())
                    ob_O, phi_O = objs[best_i], float(phis_all[best_i])
                    o3_max_viol = max(o3_max_viol, phi_R - phi_X, phi_X - phi_O)
                    o3_u_err = max(o3_u_err, abs(phi_O - float(phis_all.max().item())))
                    if phi_O - phi_X > 1e-12:
                        all_reach = False
                    rR_list.append(ob_R)
                    rX_list.append(ob_X)
                    rO_list.append(ob_O)

                rR, rX, rO = torch.stack(rR_list), torch.stack(rX_list), torch.stack(rO_list)
                d_R, dt_R = float(integer_front_bound(rR, LAMS, ups)["delta"]), covering_gap(objs, rR)
                all_r_d.append(d_R)
                all_r_dt.append(dt_R)
                if dt_R <= 1e-9:
                    continue
                d_X, dt_X = float(integer_front_bound(rX, LAMS, ups)["delta"]), covering_gap(objs, rX)
                d_O, dt_O = float(integer_front_bound(rO, LAMS, ups)["delta"]), covering_gap(objs, rO)
                dt_sup = covering_gap(objs, supported_subset(objs))
                o1_min_slack = min(o1_min_slack, d_R - dt_R, d_X - dt_X, d_O - dt_O)
                row = {
                    "family": fam, "idx": i, "n": n,
                    "delta_R": d_R, "delta_true_R": dt_R,
                    "delta_X": d_X, "delta_true_X": dt_X,
                    "delta_O": d_O, "delta_true_O": dt_O,
                    "delta_true_sup": dt_sup, "total_moves": tot_moves, "x_reaches_o_all": all_reach,
                }
                open_rows.append(row)
                by_fam[f"{fam}_n{n}"].append(row)

    comb = summarize(open_rows)
    o1_pass = o1_min_slack >= -1e-12
    o2_err_d = abs(statistics.median(all_r_d) - hr["combined_F2_F4"]["median_delta"])
    o2_err_dt = abs(statistics.median(all_r_dt) - hr["combined_F2_F4"]["median_delta_true"])
    o2_pass = (len(open_rows) == hr["combined_F2_F4"]["open_count"]) and (o2_err_d <= 1e-12) and (o2_err_dt <= 1e-12)
    o3_pass = (o3_max_viol <= 1e-12) and (o3_u_err <= 1e-12)
    go = (comb["median_delta_true_X"] <= 0.5 * comb["median_delta_true_R"]
          and comb["median_delta_X"] <= 0.75 * comb["median_delta_R"])
    decision = "FAIL" if not o1_pass else ("GO" if go else "NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"F2": "7100..7149", "F4": "7200..7249"},
        "oracles": {
            "O1": o1_pass, "O1_min_slack": o1_min_slack,
            "O2": o2_pass, "O2_open_count": len(open_rows), "O2_expected_open": hr["combined_F2_F4"]["open_count"],
            "O2_median_delta_err": o2_err_d, "O2_median_delta_true_err": o2_err_dt,
            "O3": o3_pass, "O3_max_viol": o3_max_viol, "O3_u_err": o3_u_err,
        },
        "decision": decision, "combined_open": comb,
        "by_family": {k: summarize(v) for k, v in by_fam.items()},
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} open={len(open_rows)} dR={comb['median_delta_R']:.4f} dX={comb['median_delta_X']:.4f} "
          f"dtR={comb['median_delta_true_R']:.4f} dtX={comb['median_delta_true_X']:.4f} dtO={comb['median_delta_true_O']:.4f} "
          f"dtSup={comb['median_delta_true_sup']:.4f} o1={o1_pass} o3={o3_pass} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
