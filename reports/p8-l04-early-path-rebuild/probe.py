"""P8 / L04 probe: early Frank-Wolfe path Nystrom reuse and certified beta/alpha rebuild trigger on S3 (#2602)."""
from __future__ import annotations

import importlib.util, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_gap_bound, sensor_placement

ROOT = Path(__file__).resolve().parents[2]
ELL, CG_TOLS, T_LIST, TRIGGER_BAR = 80, (1e-6, 1e-8), (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000), 4.0


def load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2553 = load_mod("p2553_probe", "reports/p8-l04-gap-safe-screening/probe.py")
    p2565 = load_mod("p2565_probe", "reports/p8-l04-nystrom-relaxed/probe.py")
    p2590 = load_mod("p2590_probe", "reports/p8-l04-precond-reuse/probe.py")

    G3 = torch.randn(300, 200, generator=torch.Generator().manual_seed(4042), dtype=torch.float64)
    U = torch.logspace(0, -6, 200, dtype=torch.float64).sqrt().unsqueeze(1) * G3.T
    n, m, k, sigma = 200, 300, 10, 1e-2
    inv_s2, K = 1.0 / (sigma * sigma), U.T @ U

    iter_data = []
    w1, w1_l1, precond_w1 = None, None, None
    for idx, t in enumerate(T_LIST):
        sp = sensor_placement(K, k, sigma=sigma, tol=1e-12, max_iter=t)
        w_t, status = sp["weights"], str(sp.get("status", ""))
        A, _, _, exact_gap = p2553.dense_eval(U, w_t, k, sigma)
        precond_f = p2565.build_nystrom(U, w_t.unsqueeze(1), inv_s2, ELL)
        if idx == 0:
            w1, w1_l1, precond_w1 = w_t.clone(), float(w_t.abs().sum()), precond_f
        rel_l1 = float((w_t - w1).abs().sum()) / w1_l1
        k0 = p2590.kappa_precond(A, None)
        kF = p2590.kappa_precond(A, precond_f)
        kR = p2590.kappa_precond(A, precond_w1)
        iter_data.append({"idx": idx, "t": t, "status": status, "w": w_t, "A": A, "exact_gap": exact_gap,
                          "rel_l1": rel_l1, "precond_f": precond_f, "k0": k0, "kF": kF, "kR": kR})

    o1_fail, o2_fail, o3_fail = None, None, None
    by_tol = {}
    for ctol in CG_TOLS:
        rows = []
        p_cur, g_ref, k_ref, t_ref = None, None, None, None
        rebuild_ts = []
        for d in iter_data:
            idx, t, w_t, A, exact_gap = d["idx"], d["t"], d["w"], d["A"], d["exact_gap"]
            lib_it = int(sensor_gap_bound(U, w_t, k, sigma=sigma, cg_tol=ctol, precond_rank=0)["cg_iterations"])
            res = {}
            for tag, pc, setup in (("0", None, 0), ("F", d["precond_f"], ELL), ("R", precond_w1, ELL if idx == 0 else 0)):
                s_it, m_it, gb = p2590.run_pcg_gap(U, w_t, k, inv_s2, ctol, pc, p2565.apply_pinv)
                res[tag] = {"sum_col_iters": s_it, "max_iter": m_it, "setup": setup, "total_matvecs": s_it + m + setup, "G_bar": gb}
                if gb < exact_gap - 1e-9 * max(1.0, abs(exact_gap)) and o2_fail is None:
                    o2_fail = {"cg_tol": ctol, "t": t, "method": tag, "G_bar": gb, "exact_gap": exact_gap}
            if res["0"]["max_iter"] != lib_it and o1_fail is None:
                o1_fail = {"cg_tol": ctol, "t": t, "probe_max_iter": res["0"]["max_iter"], "lib_cg_iterations": lib_it}

            if idx == 0:
                p_cur, g_ref, k_ref, t_ref = d["precond_f"], res["F"]["G_bar"], d["kF"], t
                S_val, alpha, beta, ratio_ba, rebuilt = None, None, None, None, False
                vT = dict(res["F"], ref_t=t, rebuilt=False)
                kT = d["kF"]
            else:
                s_it1, m_it1, gb1 = p2590.run_pcg_gap(U, w_t, k, inv_s2, ctol, p_cur, p2565.apply_pinv)
                if gb1 < exact_gap - 1e-9 * max(1.0, abs(exact_gap)) and o2_fail is None:
                    o2_fail = {"cg_tol": ctol, "t": t, "method": "T_pre", "G_bar": gb1, "exact_gap": exact_gap}
                S_val = g_ref + gb1
                S_nn = max(0.0, S_val)
                alpha = max(0.0, 1.0 - math.sqrt(2.0 * S_nn))
                beta = 1.0 + S_nn + math.sqrt(S_nn * S_nn + 2.0 * S_nn)
                ratio_ba = None if alpha == 0.0 else (beta / alpha)
                rebuilt = (alpha == 0.0) or (ratio_ba > TRIGGER_BAR)
                if rebuilt:
                    rebuild_ts.append(t)
                    p_cur, g_ref, k_ref, t_ref = d["precond_f"], res["F"]["G_bar"], d["kF"], t
                    s_it2, m_it2 = res["F"]["sum_col_iters"], res["F"]["max_iter"]
                    tot_mv = (s_it1 + m) + (ELL + s_it2 + m)
                    vT = {"sum_col_iters": s_it1 + s_it2, "max_iter": max(m_it1, m_it2), "setup": ELL,
                          "total_matvecs": tot_mv, "G_bar": res["F"]["G_bar"], "ref_t": t, "rebuilt": True}
                    kT = d["kF"]
                else:
                    kT = p2590.kappa_precond(A, p_cur)
                    if alpha > 0.0 and (kT / k_ref) > ratio_ba * (1.0 + 1e-8) and o3_fail is None:
                        o3_fail = {"cg_tol": ctol, "t": t, "obs_drift": kT / k_ref, "beta_over_alpha": ratio_ba}
                    vT = {"sum_col_iters": s_it1, "max_iter": m_it1, "setup": 0,
                          "total_matvecs": s_it1 + m, "G_bar": gb1, "ref_t": t_ref, "rebuilt": False}

            r_rf = res["R"]["total_matvecs"] / res["F"]["total_matvecs"]
            rows.append({
                "t": t, "status": d["status"], "rel_l1": d["rel_l1"], "exact_gap": exact_gap,
                "S": S_val, "alpha": alpha, "beta": beta, "beta_over_alpha": ratio_ba, "rebuilt": rebuilt,
                "kappa_0": d["k0"], "kappa_F": d["kF"], "kappa_R": d["kR"], "kappa_T": kT,
                "v0": res["0"], "vF": res["F"], "vR": res["R"], "vT": vT, "ratio_R_over_F": r_rf,
            })
            ba_s = "inf" if ratio_ba is None else f"{ratio_ba:.2f}"
            print(f"tol={ctol:.0e} t={t:4d} l1={d['rel_l1']:.3f} gap={exact_gap:.2e} b/a={ba_s:>6} reb={int(rebuilt)} "
                  f"mv(0/F/R/T)={res['0']['total_matvecs']}/{res['F']['total_matvecs']}/{res['R']['total_matvecs']}/{vT['total_matvecs']} "
                  f"R/F={r_rf:.3f} k(F/R/T)={d['kF']:.0f}/{d['kR']:.0f}/{kT:.0f}", flush=True)

        totals = {tag: sum(r[f"v{tag}"]["total_matvecs"] for r in rows) for tag in ("0", "F", "R", "T")}
        best_fr = min(totals["F"], totals["R"])
        by_tol[str(ctol)] = {
            "rows": rows, "totals": totals, "rebuild_iterates": rebuild_ts,
            "n_rebuilds": len(rebuild_ts), "rebuild_frac_post_t1": len(rebuild_ts) / (len(T_LIST) - 1),
            "max_R_over_F": max(r["ratio_R_over_F"] for r in rows),
            "T_over_min_FR": totals["T"] / best_fr,
        }

    p6 = by_tol["1e-06"]
    o_ok = (o1_fail is None) and (o2_fail is None) and (o3_fail is None)
    if not o_ok:
        decision = "FAIL"
    elif p6["max_R_over_F"] <= 1.25:
        decision = "REUSE-SUFFICES"
    elif p6["T_over_min_FR"] <= 1.10:
        decision = "TRIGGER-GO"
    elif p6["rebuild_frac_post_t1"] >= 0.80:
        decision = "TRIGGER-VACUOUS"
    else:
        decision = "TRIGGER-NO-GO"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"S3": 4042, "nystrom": 7000 + ELL}, "ell": ELL, "t_list": list(T_LIST), "trigger_bar": TRIGGER_BAR,
        "oracles": {"O1": o1_fail is None, "O1_fail": o1_fail, "O2": o2_fail is None, "O2_fail": o2_fail,
                    "O3": o3_fail is None, "O3_fail": o3_fail},
        "decision": decision, "by_tol": by_tol,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_fail is None} O2={o2_fail is None} O3={o3_fail is None} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
