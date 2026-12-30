"""P15 / L10 research probe: integer-aware upper-bound headroom on §271(c) front tolerance."""
from __future__ import annotations

import json, math, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.compound import compound_design, integer_front_bound, round_compound_design

LAMS = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
O3_GATE = {"cont": -1.3770159551759577, 3: -1.4168693728155161, 4: -1.3862943611198906,
           5: -1.4271476860285148, 8: -1.3862943611198906}


def compositions(m: int, n: int):
    if m == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in compositions(m - 1, n - i):
            yield (i,) + rest


def enum_nrun(F: torch.Tensor, n: int) -> torch.Tensor:
    m, p = F.shape
    ks = torch.tensor(list(compositions(m, n)), dtype=torch.float64)
    ws = ks / float(n)
    M = torch.einsum("bm,mp,mq->bpq", ws, F, F)
    M = 0.5 * (M + M.transpose(-1, -2))
    ev = torch.linalg.eigvalsh(M)
    M_ok = M[ev[:, 0] > 1e-12]
    if M_ok.shape[0] == 0:
        return torch.empty((0, 2), dtype=torch.float64)
    ell_d = torch.linalg.slogdet(M_ok).logabsdet / float(p)
    ell_a = -torch.linalg.inv(M_ok).diagonal(dim1=-2, dim2=-1).sum(-1).log()
    return torch.stack([ell_d, ell_a], dim=1)


def solve_continuous(F: torch.Tensor):
    sols = [compound_design(F, (float(l1), 1.0 - float(l1), 0.0), tol=1e-10) for l1 in LAMS]
    ups = torch.tensor(
        [float(l1) * float(s["objectives"][0]) + (1.0 - float(l1)) * float(s["objectives"][1]) + float(s["gap"])
         for l1, s in zip(LAMS, sols)],
        dtype=torch.float64,
    )
    return sols, ups


def eval_at_n(F: torch.Tensor, sols, ups: torch.Tensor, n: int, idx: int | None = None):
    r_list, old_r_list, round_errs, s_gt_n = [], [], 0, 0
    for l1, s in zip(LAMS, sols):
        w = s["weights"]
        clean = torch.where(w > 1e-6 * w.max(), w, torch.zeros_like(w))
        supp = int((clean > 0.0).sum().item())
        if supp > n:
            s_gt_n += 1
        try:
            rd = round_compound_design(F, w, n, (float(l1), 1.0 - float(l1), 0.0), float(s["gap"]))
            r_list.append(rd["objectives"][:2])
            if supp <= n:
                old_r_list.append(rd["objectives"][:2])
        except Exception:
            round_errs += 1
    objs = enum_nrun(F, n)
    r_t = torch.stack(r_list, dim=0)
    delta = float(integer_front_bound(r_t, LAMS, ups)["delta"])
    u_int = (LAMS[:, None] * objs[None, :, 0] + (1.0 - LAMS)[:, None] * objs[None, :, 1]).max(dim=1).values
    delta_int = float(integer_front_bound(r_t, LAMS, u_int)["delta"])
    diff_all = torch.clamp(objs[:, None, :] - r_t[None, :, :], min=0.0).amax(dim=-1).amin(dim=-1)
    delta_true = float(diff_all.max())
    old_delta = old_delta_true = None
    if old_r_list:
        old_t = torch.stack(old_r_list, dim=0)
        old_delta = float(integer_front_bound(old_t, LAMS, ups)["delta"])
        old_delta_true = float(torch.clamp(objs[:, None, :] - old_t[None, :, :], min=0.0).amax(dim=-1).amin(dim=-1).max())
    is_open = delta_true > 1e-9
    h = (delta_int / delta) if (is_open and delta > 0.0) else None
    return {
        "idx": idx, "n": n, "n_designs": int(objs.shape[0]),
        "round_errs": round_errs, "s_gt_n_count": s_gt_n,
        "all_11_rounded": round_errs == 0,
        "delta": delta, "delta_int": delta_int, "delta_true": delta_true,
        "old_delta": old_delta, "old_delta_true": old_delta_true,
        "open": is_open, "headroom": h,
        "finite_lam_residual": delta_int - delta_true,
        "o1_slack_top": delta - delta_int, "o1_slack_bot": delta_int - delta_true,
        "o2_max_viol": float((u_int - ups).max().item()),
    }


def summarize_open(rows: list[dict]) -> dict:
    op = [r for r in rows if r["open"]]
    hs = [r["headroom"] for r in op]
    resids = [r["finite_lam_residual"] for r in op]
    return {
        "total": len(rows),
        "all_11_rounded": sum(1 for r in rows if r["all_11_rounded"]),
        "open_count": len(op),
        "median_h": statistics.median(hs) if hs else None,
        "frac_h_le_05": (sum(1 for x in hs if x <= 0.5) / len(hs)) if hs else None,
        "median_finite_lam_residual": statistics.median(resids) if resids else None,
        "median_delta": statistics.median(r["delta"] for r in rows),
        "median_delta_int": statistics.median(r["delta_int"] for r in rows),
        "median_delta_true": statistics.median(r["delta_true"] for r in rows),
    }


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    prev = json.loads(Path("reports/p15-l10-unsupported-front/results.json").read_text(encoding="utf-8"))

    # O3: §271(e) oracle
    xs = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    F1 = torch.stack([torch.ones_like(xs), xs, xs * xs], dim=1)
    s_half = compound_design(F1, (0.5, 0.5, 0.0), tol=1e-12)
    phi_cont = 0.5 * float(s_half["objectives"][0] + s_half["objectives"][1])
    o3_errs = {"cont": abs(phi_cont - O3_GATE["cont"])}
    for n in (3, 4, 5, 8):
        rd = round_compound_design(F1, s_half["weights"], n, (0.5, 0.5, 0.0), float(s_half["gap"]))
        o3_errs[str(n)] = abs(float(rd["value"]) - O3_GATE[n])
    o3_max = max(o3_errs.values())

    # F2 (50 instances, n in {4, 6})
    f2_rows = {4: [], 6: []}
    for i in range(50):
        F = torch.randn(6, 3, generator=torch.Generator().manual_seed(7100 + i), dtype=torch.float64)
        sols, ups = solve_continuous(F)
        for n in (4, 6):
            f2_rows[n].append(eval_at_n(F, sols, ups, n, i))

    # F4 (50 instances, n in {5, 7})
    f4_rows = {5: [], 7: []}
    for i in range(50):
        F = torch.randn(6, 3, generator=torch.Generator().manual_seed(7200 + i), dtype=torch.float64)
        sols, ups = solve_continuous(F)
        for n in (5, 7):
            f4_rows[n].append(eval_at_n(F, sols, ups, n, i))

    # F3 (duplicate row, n = 3)
    F3 = torch.cat([F1, F1[2:3]], dim=0)
    sols3, ups3 = solve_continuous(F3)
    f3_row = eval_at_n(F3, sols3, ups3, 3, 0)

    # O4: compare F2 medians on earlier-rounded subset against previous results.json
    o4 = {}
    for n in (4, 6):
        ok_old = [r for r in f2_rows[n] if r["old_delta"] is not None]
        mid = len(ok_old) // 2
        med_d = sorted(r["old_delta"] for r in ok_old)[mid]
        med_dt = sorted(r["old_delta_true"] for r in ok_old)[mid]
        err_d = abs(med_d - prev["F2"][str(n)]["median_delta"])
        err_dt = abs(med_dt - prev["F2"][str(n)]["median_delta_true"])
        # Also verify exact match between new and old where all 11 had S <= n
        exact_diff = max(
            max(abs(r["delta"] - r["old_delta"]), abs(r["delta_true"] - r["old_delta_true"]))
            for r in f2_rows[n] if r["s_gt_n_count"] == 0
        )
        o4[str(n)] = {
            "prev_rounded_ok": len(ok_old),
            "median_delta_err": err_d, "median_delta_true_err": err_dt,
            "new_vs_old_all_s_le_n_max_err": exact_diff,
            "pass": max(err_d, err_dt, exact_diff) <= 1e-12,
        }

    all_rows = f2_rows[4] + f2_rows[6] + f4_rows[5] + f4_rows[7] + [f3_row]
    o1_min_top = min(r["o1_slack_top"] for r in all_rows)
    o1_min_bot = min(r["o1_slack_bot"] for r in all_rows)
    o2_max = max(r["o2_max_viol"] for r in all_rows)

    f2_f4_rows = f2_rows[4] + f2_rows[6] + f4_rows[5] + f4_rows[7]
    combined = summarize_open(f2_f4_rows)
    go = (combined["open_count"] >= 10) and (combined["median_h"] is not None) and (combined["median_h"] <= 0.5)
    f2_n4_prev_failed = [
        {"idx": r["idx"], "all_11_rounded": r["all_11_rounded"], "round_errs": r["round_errs"],
         "delta": r["delta"], "delta_int": r["delta_int"], "delta_true": r["delta_true"]}
        for r in f2_rows[4] if r["old_delta"] is None
    ]

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"F2": "7100..7149", "F4": "7200..7249"},
        "oracles": {
            "O1_min_delta_minus_delta_int": o1_min_top, "O1_min_delta_int_minus_delta_true": o1_min_bot,
            "O1": (o1_min_top >= -1e-12) and (o1_min_bot >= -1e-12),
            "O2_max_u_int_minus_u": o2_max, "O2": o2_max <= 1e-12,
            "O3_max_err": o3_max, "O3": o3_max <= 1e-12,
            "O4": o4, "O4_pass": all(v["pass"] for v in o4.values()),
        },
        "decision": "GO" if go else "NO-GO",
        "combined_F2_F4": combined,
        "by_family": {
            "F2_n4": summarize_open(f2_rows[4]),
            "F2_n6": summarize_open(f2_rows[6]),
            "F4_n5": summarize_open(f4_rows[5]),
            "F4_n7": summarize_open(f4_rows[7]),
        },
        "F3": f3_row,
        "F2_n4_prev_failed": f2_n4_prev_failed,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={out['decision']} open={combined['open_count']} med_h={combined['median_h']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
