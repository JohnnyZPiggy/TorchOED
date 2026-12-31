"""P8 / L05 probe: certified swap local search via sensor_swap_bounds_batch vs per-swap §338 (#2601)."""
from __future__ import annotations

import importlib.util, json, os, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import sensor_swap_bounds, sensor_swap_bounds_batch

ROOT = Path(__file__).resolve().parents[2]
T_STEPS, N_SWAPS, R_LIST, CG_TOLS, CG_MAX_ITER, REPEATS = 8, 49, (1, 4), (1e-4, 1e-8), 1000, 3


def load_make_base():
    spec = importlib.util.spec_from_file_location("lr_probe", ROOT / "reports/p8-l05-lowrank-differences/probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.make_base


def draw_candidates(w: torch.Tensor, b_idx: int, r: int, t: int) -> tuple[torch.Tensor, torch.Tensor]:
    sel = torch.nonzero(w > 0.5).flatten()
    unsel = torch.nonzero(w <= 0.5).flatten()
    k_sel, n_unsel = int(sel.numel()), int(unsel.numel())
    g = torch.Generator().manual_seed(200000 + 10000 * b_idx + 1000 * r + t)
    rem = torch.empty((N_SWAPS, r), dtype=torch.int64)
    add = torch.empty((N_SWAPS, r), dtype=torch.int64)
    for j in range(N_SWAPS):
        rem[j] = sel[torch.randperm(k_sel, generator=g)[:r]]
        add[j] = unsel[torch.randperm(n_unsel, generator=g)[:r]]
    return rem, add


def run_search(U: torch.Tensor, w0: torch.Tensor, sigma: float, b_idx: int, r: int, ctol: float, method: str, record: bool = False):
    w = w0.clone()
    total_mv, n_cert, n_eval = 0, 0, 0
    accepted: list[tuple[list[int], list[int]]] = []
    trace = []
    stop_step = None
    for t in range(T_STEPS):
        rem, add = draw_candidates(w, b_idx, r, t)
        if method == "S0":
            res = sensor_swap_bounds_batch(U, w, rem, add, sigma=sigma, cg_tol=ctol, cg_max_iter=CG_MAX_ITER, precond_rank=0)
            lo, hi, cert, mv = res["lower"], res["upper"], res["certified"], int(res["matvecs"])
        elif method == "SP":
            gen = torch.Generator().manual_seed(7200)
            res = sensor_swap_bounds_batch(U, w, rem, add, sigma=sigma, cg_tol=ctol, cg_max_iter=CG_MAX_ITER, precond_rank=200, generator=gen)
            lo, hi, cert, mv = res["lower"], res["upper"], res["certified"], int(res["matvecs"])
        else:
            lo = torch.empty(N_SWAPS, dtype=torch.float64)
            hi = torch.empty(N_SWAPS, dtype=torch.float64)
            cert = torch.ones(N_SWAPS, dtype=torch.bool)
            mv = 0
            for j in range(N_SWAPS):
                rj = sensor_swap_bounds(U, w, rem[j], add[j], sigma=sigma, cg_tol=ctol, cg_max_iter=CG_MAX_ITER)
                lo[j], hi[j], mv = float(rj["lower"]), float(rj["upper"]), mv + int(rj["matvecs"])
        total_mv += mv
        n_eval += N_SWAPS
        n_cert += int(cert.sum())
        lo_eff = torch.where(cert, lo, torch.full_like(lo, float("-inf")))
        j_best = int(torch.argmax(lo_eff))
        best_lo = float(lo_eff[j_best])
        chosen = j_best if best_lo > 0.0 else None
        if record:
            trace.append({"t": t, "w_sel": torch.nonzero(w > 0.5).flatten().tolist(), "rem": rem, "add": add,
                          "lo": lo, "hi": hi, "cert": cert, "chosen": chosen})
        if chosen is None:
            stop_step = t
            break
        r_idx, a_idx = rem[chosen], add[chosen]
        accepted.append((sorted(r_idx.tolist()), sorted(a_idx.tolist())))
        w[r_idx] = 0.0
        w[a_idx] = 1.0
    return {
        "steps_completed": len(accepted) + (1 if stop_step is not None else 0),
        "accepted_swaps": len(accepted), "stop_step": stop_step, "matvecs": total_mv,
        "certified_frac": n_cert / max(1, n_eval), "accepted_seq": accepted, "trace": trace,
    }


def dense_truth_step(U: torch.Tensor, w_sel: list[int], inv_s2: float, rem: torch.Tensor, add: torch.Tensor) -> list[float]:
    n = U.shape[0]
    I_n = torch.eye(n, dtype=torch.float64)
    U_s = U[:, w_sel]
    A0 = I_n + inv_s2 * (U_s @ U_s.T)
    psi0 = float(torch.linalg.slogdet(A0).logabsdet)
    out = []
    for j in range(rem.shape[0]):
        U_out, U_in = U[:, rem[j]], U[:, add[j]]
        Aj = A0 - inv_s2 * (U_out @ U_out.T) + inv_s2 * (U_in @ U_in.T)
        out.append(float(torch.linalg.slogdet(0.5 * (Aj + Aj.T)).logabsdet) - psi0)
    return out


def seq_agreement(seq_a: list, seq_b: list) -> float:
    n_steps = max(len(seq_a), len(seq_b))
    if n_steps == 0:
        return 1.0
    same = sum(1 for i in range(n_steps) if (seq_a[i] if i < len(seq_a) else None) == (seq_b[i] if i < len(seq_b) else None))
    return same / n_steps


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    make_base = load_make_base()
    rows = []
    o1_fail, o1_max_err, o1_false_imp = None, 0.0, 0
    o2_fail, o2_max_diff = None, 0.0
    truth_cache: dict[tuple, list[float]] = {}

    for b_idx, bname in enumerate(("L1", "L2")):
        U, w0, s2, _ = make_base(bname)
        inv_s2, sigma = 1.0 / s2, s2 ** 0.5
        for r in R_LIST:
            for ctol in CG_TOLS:
                m_res = {}
                for method in ("S0", "SP", "I"):
                    walls, cpus = [], []
                    rec = None
                    for rep in range(REPEATS):
                        tw0, tc0 = time.perf_counter(), time.process_time()
                        out_r = run_search(U, w0, sigma, b_idx, r, ctol, method, record=(rep == 0))
                        walls.append(time.perf_counter() - tw0)
                        cpus.append(time.process_time() - tc0)
                        if rep == 0:
                            rec = out_r
                    dense_matches, false_imp = 0, 0
                    for st in rec["trace"]:
                        key = (bname, r, st["t"], tuple(st["w_sel"]))
                        if key not in truth_cache:
                            truth_cache[key] = dense_truth_step(U, st["w_sel"], inv_s2, st["rem"], st["add"])
                        truths = truth_cache[key]
                        lo, hi, cert = st["lo"], st["hi"], st["cert"]
                        for j, tv in enumerate(truths):
                            if bool(cert[j]):
                                err = max(float(lo[j]) - tv, tv - float(hi[j]), 0.0)
                                o1_max_err = max(o1_max_err, err)
                                if err > 1e-9 * max(1.0, abs(tv)) and o1_fail is None:
                                    o1_fail = {"base": bname, "r": r, "cg_tol": ctol, "method": method, "t": st["t"], "j": j,
                                               "truth": tv, "lo": float(lo[j]), "hi": float(hi[j]), "err": err}
                        j_dense = max(range(N_SWAPS), key=lambda j: truths[j])
                        if st["chosen"] is None:
                            if truths[j_dense] <= 0.0:
                                dense_matches += 1
                        else:
                            if truths[st["chosen"]] <= 0.0:
                                false_imp += 1
                                o1_false_imp += 1
                                if o1_fail is None:
                                    o1_fail = {"base": bname, "r": r, "cg_tol": ctol, "method": method, "t": st["t"],
                                               "false_improvement": truths[st["chosen"]]}
                            if st["chosen"] == j_dense and truths[j_dense] > 0.0:
                                dense_matches += 1
                    m_res[method] = {
                        "base": bname, "r": r, "cg_tol": ctol, "method": method,
                        "steps_completed": rec["steps_completed"], "accepted_swaps": rec["accepted_swaps"],
                        "stop_step": rec["stop_step"], "matvecs": rec["matvecs"],
                        "wall_sec": round(statistics.median(walls), 6),
                        "wall_repeats": [round(x, 6) for x in walls],
                        "cpu_sec": round(sum(cpus), 6),
                        "cpu_med_sec": round(statistics.median(cpus), 6),
                        "agree_dense_best": dense_matches / max(1, rec["steps_completed"]),
                        "certified_frac": rec["certified_frac"], "false_improvements": false_imp,
                        "accepted_seq": rec["accepted_seq"], "_step0": rec["trace"][0],
                    }

                if ctol == 1e-8:
                    s0_0, sp_0 = m_res["S0"]["_step0"], m_res["SP"]["_step0"]
                    if not (bool(s0_0["cert"].all()) and bool(sp_0["cert"].all())):
                        if o2_fail is None:
                            o2_fail = {"base": bname, "r": r, "reason": "uncertified on step 0"}
                    else:
                        d_lo = float((sp_0["lo"] - s0_0["lo"]).abs().max())
                        d_hi = float((sp_0["hi"] - s0_0["hi"]).abs().max())
                        d_max = max(d_lo, d_hi)
                        o2_max_diff = max(o2_max_diff, d_max)
                        if d_max > 1e-6 and o2_fail is None:
                            o2_fail = {"base": bname, "r": r, "d_lo": d_lo, "d_hi": d_hi}

                seq_I = m_res["I"]["accepted_seq"]
                for method in ("S0", "SP", "I"):
                    row = {k: v for k, v in m_res[method].items() if k != "_step0"}
                    row["agree_with_I"] = 1.0 if method == "I" else seq_agreement(row["accepted_seq"], seq_I)
                    row["wall_ratio_vs_I"] = row["wall_sec"] / m_res["I"]["wall_sec"]
                    row["matvec_ratio_vs_I"] = row["matvecs"] / max(1, m_res["I"]["matvecs"])
                    rows.append(row)
                    print(f"{bname} r={r} tol={ctol:.0e} {method}: acc={row['accepted_swaps']}/{row['steps_completed']} "
                          f"mv={row['matvecs']} wall={row['wall_sec']:.3f}s (vsI={row['wall_ratio_vs_I']:.3f}) "
                          f"agrI={row['agree_with_I']:.2f} agrD={row['agree_dense_best']:.2f} cert={row['certified_frac']:.2f}", flush=True)

    # O3: reproducibility of SP on L1, r=1, cg_tol=1e-8
    U_l1, w0_l1, s2_l1, _ = make_base("L1")
    re_sp = run_search(U_l1, w0_l1, s2_l1 ** 0.5, 0, 1, 1e-8, "SP", record=False)
    ref_sp = next(x for x in rows if x["base"] == "L1" and x["r"] == 1 and x["cg_tol"] == 1e-8 and x["method"] == "SP")
    o3_pass = re_sp["accepted_seq"] == ref_sp["accepted_seq"]

    o_ok = (o1_fail is None) and (o1_false_imp == 0) and (o2_fail is None) and o3_pass
    l2_sp = [x for x in rows if x["base"] == "L2" and x["method"] == "SP"]
    if not o_ok:
        decision = "FAIL"
    elif len(l2_sp) == 4 and all(x["wall_ratio_vs_I"] <= 0.5 and x["agree_with_I"] >= 0.9 for x in l2_sp):
        decision = "BATCH-SEARCH-GO"
    elif len(l2_sp) == 4 and all(x["matvec_ratio_vs_I"] <= 0.5 for x in l2_sp):
        decision = "BATCH-MATVEC-ONLY"
    else:
        decision = "NO-GO"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"candidates": "200000 + 10000*b + 1000*r + t (b=0 L1, b=1 L2, r in {1,4}, t=0..7)", "precond": 7200},
        "oracles": {"O1": (o1_fail is None and o1_false_imp == 0), "O1_max_err": o1_max_err, "O1_false_improvements": o1_false_imp,
                    "O1_fail": o1_fail, "O2": o2_fail is None, "O2_max_diff": o2_max_diff, "O2_fail": o2_fail, "O3": o3_pass},
        "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={out['oracles']['O1']} O2={out['oracles']['O2']} O3={o3_pass} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
