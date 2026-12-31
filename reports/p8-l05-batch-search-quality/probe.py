"""P8 / L05 probe: trajectory-independent search quality of SP vs I and dense greedy (#2613 + A1)."""
from __future__ import annotations
import importlib.util, json, math, platform, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]


def load_2607():
    spec = importlib.util.spec_from_file_location("p2607", ROOT / "reports/p8-l05-batch-swap-search/probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def dense_psi(U: torch.Tensor, w_sel: list[int], inv_s2: float) -> float:
    Us = U[:, w_sel]
    A = torch.eye(U.shape[0], dtype=torch.float64) + inv_s2 * (Us @ Us.T)
    return float(torch.linalg.slogdet(0.5 * (A + A.T)).logabsdet)


def run_dense_greedy(p2607, U: torch.Tensor, w0: torch.Tensor, inv_s2: float, b_idx: int, r: int, t_steps: int):
    w = w0.clone(); accepted, trace, stop_step = [], [], None
    for t in range(t_steps):
        rem, add = p2607.draw_candidates(w, b_idx, r, t)
        w_sel = torch.nonzero(w > 0.5).flatten().tolist()
        truths = p2607.dense_truth_step(U, w_sel, inv_s2, rem, add)
        j_best = max(range(len(truths)), key=lambda j: truths[j])
        chosen = j_best if truths[j_best] > 0.0 else None
        trace.append({"t": t, "w_sel": w_sel, "rem": rem, "add": add, "truths": truths, "chosen": chosen})
        if chosen is None:
            stop_step = t; break
        r_idx, a_idx = rem[chosen], add[chosen]
        accepted.append((sorted(r_idx.tolist()), sorted(a_idx.tolist())))
        w[r_idx] = 0.0; w[a_idx] = 1.0
    return {"steps_completed": len(accepted) + (1 if stop_step is not None else 0), "accepted_swaps": len(accepted),
            "stop_step": stop_step, "matvecs": 0, "accepted_seq": accepted, "trace": trace,
            "final_sel": torch.nonzero(w > 0.5).flatten().tolist()}


def eval_trace(p2607, U, w0_sel, psi0, inv_s2, bname, r, rec, is_dense, tcache):
    w = torch.zeros(U.shape[1], dtype=torch.float64); w[w0_sel] = 1.0
    for ri, ai in rec["accepted_seq"]:
        w[ri] = 0.0; w[ai] = 1.0
    final_sel = rec["final_sel"] if is_dense else torch.nonzero(w > 0.5).flatten().tolist()
    dpsi_final = dense_psi(U, final_sel, inv_s2) - psi0
    regrets, f_bounds, c_bounds = [], [], []
    sum_a, sum_B, false_imp, unres, o1_viol, stop_reason = 0.0, 0.0, 0, 0, None, "completed"
    for st in rec["trace"]:
        if is_dense:
            truths = st["truths"]
        else:
            key = (bname, r, st["t"], tuple(st["w_sel"]))
            if key not in tcache:
                tcache[key] = p2607.dense_truth_step(U, st["w_sel"], inv_s2, st["rem"], st["add"])
            truths = tcache[key]
        B_t = max(0.0, max(truths))
        chosen = st["chosen"]
        a_t = truths[chosen] if chosen is not None else 0.0
        if chosen is not None and a_t <= 0.0:
            false_imp += 1
        reg_t = B_t - a_t
        regrets.append(reg_t); sum_a += a_t; sum_B += B_t
        if not is_dense:
            lo, hi, cert = st["lo"], st["hi"], st["cert"]
            l_ch = float(lo[chosen]) if chosen is not None else 0.0
            all_cert = bool(cert.all())
            u_cert = max([0.0] + [float(hi[j]) for j in range(len(truths)) if bool(cert[j])])
            c_bounds.append(u_cert - l_ch)
            if all_cert:
                c_t = u_cert - l_ch; f_bounds.append(c_t)
                if reg_t > c_t + 1e-9 and o1_viol is None:
                    o1_viol = {"t": st["t"], "regret": reg_t, "bound": c_t, "excess": reg_t - c_t}
            else:
                unres += 1
            if chosen is None:
                stop_reason = "certified_local_stop" if (all_cert and all(float(hi[j]) <= 0.0 for j in range(len(truths)))) else "no_certified_improvement"
        elif chosen is None:
            stop_reason = "dense_local_stop"
    return {
        "steps_completed": rec["steps_completed"], "accepted_swaps": rec["accepted_swaps"],
        "stop_step": rec["stop_step"], "stop_reason": stop_reason, "matvecs": rec["matvecs"],
        "delta_psi_final": dpsi_final, "sum_a_t": sum_a, "sum_B_t": sum_B, "telescope_err": abs(dpsi_final - sum_a),
        "regret_max": max(regrets) if regrets else 0.0, "regret_sum": sum(regrets),
        "bound_max": max(f_bounds) if f_bounds else None,
        "cert_subset_bound_max": max(c_bounds) if c_bounds else None,
        "unresolved_steps": unres, "false_improvements": false_imp,
        "o1_viol": o1_viol, "accepted_seq": rec["accepted_seq"],
    }


def check_o4() -> dict:
    A = [Fraction(1 + b * b) for b in (1, 3, 10, 2)]  # (2, 10, 101, 5)
    d_rat, a_rat, reg_rat = A[1] / A[0], A[2] / A[0], A[1] / A[3]
    sf_rat = (a_rat / reg_rat) / d_rat  # 101/20
    sf_log = math.log(float(sf_rat))
    assert sf_rat == Fraction(101, 20) and sf_log > 0.0
    return {"pass": True, "A": [int(x) for x in A], "d_ratio": str(d_rat), "a_ratio": str(a_rat),
            "regret_ratio": str(reg_rat), "shortfall_ratio": str(sf_rat), "shortfall_log": sf_log}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2607 = load_2607(); make_base = p2607.load_make_base()
    ref2607 = json.loads((ROOT / "reports/p8-l05-batch-swap-search/results.json").read_text(encoding="utf-8"))
    ref_map = {(r["base"], r["r"], r["cg_tol"], r["method"]): r for r in ref2607["rows"]}
    tcache, rows_t8, rows_t20 = {}, [], []
    o1_fail, o2_diffs, o3_max_err = None, [], 0.0

    for b_idx, bname in enumerate(("L1", "L2")):
        U, w0, s2, _ = make_base(bname); inv_s2, sigma = 1.0 / s2, s2 ** 0.5
        w0_sel = torch.nonzero(w0 > 0.5).flatten().tolist(); psi0 = dense_psi(U, w0_sel, inv_s2)
        for r in (1, 4):
            tw = time.perf_counter(); rec_d = run_dense_greedy(p2607, U, w0, inv_s2, b_idx, r, 8)
            wall_d = round(time.perf_counter() - tw, 6)
            ev_d = eval_trace(p2607, U, w0_sel, psi0, inv_s2, bname, r, rec_d, True, tcache)
            o3_max_err = max(o3_max_err, ev_d["telescope_err"])
            for ctol in (1e-4, 1e-8):
                rows_t8.append({"base": bname, "r": r, "cg_tol": ctol, "T": 8, "method": "D", "wall_sec": wall_d, **ev_d})
                for m in ("S0", "SP", "I"):
                    tw = time.perf_counter(); rec = p2607.run_search(U, w0, sigma, b_idx, r, ctol, m, record=True)
                    wall_m = round(time.perf_counter() - tw, 6)
                    ev = eval_trace(p2607, U, w0_sel, psi0, inv_s2, bname, r, rec, False, tcache)
                    if ev["o1_viol"] is not None and o1_fail is None:
                        o1_fail = {"base": bname, "r": r, "cg_tol": ctol, "T": 8, "method": m, **ev["o1_viol"]}
                    o3_max_err = max(o3_max_err, ev["telescope_err"])
                    ref = ref_map[(bname, r, ctol, m)]
                    seq_list = [[a, b] for a, b in rec["accepted_seq"]]
                    if seq_list != ref["accepted_seq"] or rec["matvecs"] != ref["matvecs"]:
                        o2_diffs.append({"base": bname, "r": r, "cg_tol": ctol, "method": m, "mv": rec["matvecs"],
                                         "ref_mv": ref["ref_mv"] if "ref_mv" in ref else ref["matvecs"], "seq_eq": seq_list == ref["accepted_seq"]})
                    rows_t8.append({"base": bname, "r": r, "cg_tol": ctol, "T": 8, "method": m, "wall_sec": wall_m, **ev})
                    print(f"T8 {bname} r={r} tol={ctol:.0e} {m}: dPsi={ev['delta_psi_final']:.6f} reg={ev['regret_sum']:.2e} unres={ev['unresolved_steps']} mv={ev['matvecs']}", flush=True)
        if bname == "L2":
            p2607.T_STEPS = 20
            try:
                for r in (1, 4):
                    for m, is_d in (("D", True), ("SP", False)):
                        tw = time.perf_counter()
                        rec = run_dense_greedy(p2607, U, w0, inv_s2, b_idx, r, 20) if is_d else p2607.run_search(U, w0, sigma, b_idx, r, 1e-8, "SP", record=True)
                        wall_m = round(time.perf_counter() - tw, 6)
                        ev = eval_trace(p2607, U, w0_sel, psi0, inv_s2, bname, r, rec, is_d, tcache)
                        if ev["o1_viol"] is not None and o1_fail is None:
                            o1_fail = {"base": bname, "r": r, "cg_tol": 1e-8, "T": 20, "method": m, **ev["o1_viol"]}
                        o3_max_err = max(o3_max_err, ev["telescope_err"])
                        rows_t20.append({"base": bname, "r": r, "cg_tol": 1e-8, "T": 20, "method": m, "wall_sec": wall_m, **ev})
                        print(f"T20 L2 r={r} {m}: dPsi={ev['delta_psi_final']:.6f} reg={ev['regret_sum']:.2e} unres={ev['unresolved_steps']} mv={ev['matvecs']}", flush=True)
            finally:
                p2607.T_STEPS = 8

    o4 = check_o4()
    o1_ok, o2_ok, o3_ok = (o1_fail is None), (len(o2_diffs) == 0), (o3_max_err <= 1e-9)
    t8 = {(x["base"], x["r"], x["cg_tol"], x["method"]): x for x in rows_t8}
    t20 = {(x["r"], x["method"]): x for x in rows_t20}
    sp_l2 = [t8[("L2", r, tol, "SP")] for r in (1, 4) for tol in (1e-4, 1e-8)] + [t20[(r, "SP")] for r in (1, 4)]
    sp_safe = all(x["false_improvements"] == 0 and x["unresolved_steps"] == 0 for x in sp_l2)
    ok_all, ok_1e8 = True, True
    for r in (1, 4):
        for tol in (1e-4, 1e-8):
            sp, iv, dv = t8[("L2", r, tol, "SP")], t8[("L2", r, tol, "I")], t8[("L2", r, tol, "D")]
            ok = sp["delta_psi_final"] >= 0.99 * iv["delta_psi_final"] and sp["delta_psi_final"] >= 0.95 * dv["delta_psi_final"]
            ok_all = ok_all and ok
            if tol == 1e-8:
                ok_1e8 = ok_1e8 and ok
        ok20 = t20[(r, "SP")]["delta_psi_final"] >= 0.95 * t20[(r, "D")]["delta_psi_final"]
        ok_all, ok_1e8 = ok_all and ok20, ok_1e8 and ok20
    base_ok = o1_ok and o2_ok and o3_ok and o4["pass"] and sp_safe
    decision = "SEARCH-QUALITY-GO" if (base_ok and ok_all) else ("SEARCH-QUALITY-LOOSE" if (base_ok and ok_1e8) else "NO-GO")

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
            "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"candidates": "200000 + 10000*b + 1000*r + t (b=0 L1, b=1 L2, r in {1,4}, t=0..7 or 0..19)", "precond": 7200},
        "oracles": {"O1": o1_ok, "O1_fail": o1_fail, "O2": o2_ok, "O2_diffs": o2_diffs,
                    "O3": o3_ok, "O3_max_err": o3_max_err, "O4": o4, "SP_safe_and_finite": sp_safe},
        "decision": decision, "rows_t8": rows_t8, "rows_t20": rows_t20,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_ok} O2={o2_ok} O3={o3_ok} O4={o4['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
