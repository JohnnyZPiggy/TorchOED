"""P8/L05 probe: §357 Woodbury carried-solve drift vs fresh SP along 20-step L2 search (#2619)."""
from __future__ import annotations

from fractions import Fraction
import importlib.util, json, os, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import _block_pcg, _bracket_348, _nystrom_precond

ROOT = Path(__file__).resolve().parents[2]
T_STEPS, CG_TOL, CG_MAX_ITER, RANK, SEED_PREC, SEED_O2 = 20, 1e-8, 1000, 200, 7200, 2619


def load_batch_probe():
    spec = importlib.util.spec_from_file_location("bs_probe", ROOT / "reports/p8-l05-batch-swap-search/probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.T_STEPS = T_STEPS
    return mod


def check_o4() -> dict:
    a0, z0, z1 = Fraction(2), Fraction(1), Fraction(1)
    x0, x1 = Fraction(1, 2), Fraction(1, 4)
    e0, e1 = z0 - a0 * x0, z1 - a0 * x1
    h = Fraction(1) + z1 * x1
    m0, m1 = (z1 * x0) / h, (z1 * x1) / h
    xt0, xt1 = x0 - x1 * m0, x1 - x1 * m1
    a1 = a0 + z1 * z1
    er0, er1 = z0 - a1 * xt0, z1 - a1 * xt1
    ok = (m0 == Fraction(2, 5) and m1 == Fraction(1, 5)
          and er0 == Fraction(-1, 5) and er1 == Fraction(2, 5)
          and er0 == e0 - e1 * m0 and er1 == e1 - e1 * m1)
    return {"pass": ok, "M": [str(m0), str(m1)], "E1": [str(er0), str(er1)]}


def run_r(mod, U: torch.Tensor, w0: torch.Tensor, s2: float, r: int, ref_2607: dict) -> tuple[dict, dict | None]:
    inv_s2, sigma = 1.0 / s2, s2 ** 0.5
    scale = inv_s2 ** 0.5
    Z_all = U * scale
    m = U.shape[1]

    sp_step_mv: list[int] = []
    orig_batch = mod.sensor_swap_bounds_batch
    def spy_batch(*args, **kwargs):
        res = orig_batch(*args, **kwargs)
        sp_step_mv.append(int(res["matvecs"]))
        return res
    mod.sensor_swap_bounds_batch = spy_batch
    tw_sp0 = time.perf_counter()
    sp = mod.run_search(U, w0, sigma, 1, r, CG_TOL, "SP", record=True)
    sp_wall = time.perf_counter() - tw_sp0
    mod.sensor_swap_bounds_batch = orig_batch

    o3_seq_match = [[r_, a_] for r_, a_ in sp["accepted_seq"][:8]] == ref_2607["accepted_seq"]
    o3_mv_match = sum(sp_step_mv[:8]) == int(ref_2607["matvecs"])

    tw_w0 = time.perf_counter()
    w = w0.clone()
    w_col = w.unsqueeze(1)
    precond = _nystrom_precond(U, w_col, inv_s2, RANK, torch.Generator().manual_seed(SEED_PREC))
    X, cg0 = _block_pcg(U, w_col, inv_s2, Z_all, CG_TOL * Z_all.norm(dim=0), CG_MAX_ITER, precond)
    w_cum_mv = m * (cg0 + 1) + RANK
    E0_all = Z_all - (X + inv_s2 * (U @ (w_col * (U.T @ X))))
    e0_frob = float(E0_all.norm("fro"))
    prod_factor = 1.0
    w_wall_setup = time.perf_counter() - tw_w0

    steps_out, sp_cum_mv = [], 0
    t_star, agree_cnt, false_imp, max_cont_err = None, 0, 0, 0.0
    o1_fail, o2_out = None, None
    w_wall_loop = 0.0
    for idx_t, st in enumerate(sp["trace"]):
        t = st["t"]
        rem, add = st["rem"], st["add"]
        sp_cum_mv += sp_step_mv[idx_t]
        w_col = w.unsqueeze(1)

        tl0 = time.perf_counter()
        D_all, R_all = torch.unique(add), torch.unique(rem)
        n_d = int(D_all.numel())
        cols = torch.cat((D_all, R_all))
        p_step = int(cols.numel())
        Z_s, X_s = Z_all[:, cols], X[:, cols]
        AX_s = X_s + inv_s2 * (U @ (w_col * (U.T @ X_s)))
        E_s = Z_s - AX_s
        w_cum_mv += p_step

        ZtX = Z_s.T @ X_s
        C = ZtX + ZtX.T - X_s.T @ AX_s
        C = 0.5 * (C + C.T)
        EtE = E_s.T @ E_s
        EtE = 0.5 * (EtE + EtE.T)
        U_all = C + EtE

        N = rem.shape[0]
        lo_w = U.new_full((N,), float("-inf"))
        hi_w = U.new_full((N,), float("inf"))
        cert_w = torch.zeros(N, dtype=torch.bool)
        b_min = float("inf")
        for j in range(N):
            ii = torch.searchsorted(D_all, add[j])
            io = n_d + torch.searchsorted(R_all, rem[j])
            ib = torch.cat((ii, io))
            l_in, u_in, b_in = _bracket_348(
                C[ii][:, ii], C[ii][:, io], C[io][:, io],
                U_all[ii][:, ii], U_all[ii][:, io], U_all[io][:, io], EtE[ib][:, ib],
            )
            Ew = EtE[io][:, io]
            EtE_out = torch.cat((torch.cat((Ew, Ew), dim=1), torch.cat((Ew, Ew), dim=1)), dim=0)
            l_out, u_out, b_out = _bracket_348(
                C[io][:, io], C[io][:, io], C[io][:, io],
                U_all[io][:, io], U_all[io][:, io], U_all[io][:, io], EtE_out,
            )
            b_min = min(b_min, b_in, b_out)
            if b_in > 0.0 and b_out > 0.0:
                lo_w[j], hi_w[j], cert_w[j] = l_in - u_out, u_in - l_out, True
        w_wall_loop += time.perf_counter() - tl0

        E_all = Z_all - (X + inv_s2 * (U @ (w_col * (U.T @ X))))
        e_frob = float(E_all.norm("fro"))
        bound_c = e0_frob * prod_factor

        truths = mod.dense_truth_step(U, st["w_sel"], inv_s2, rem, add)
        for j, tv in enumerate(truths):
            if bool(cert_w[j]):
                err = max(float(lo_w[j]) - tv, tv - float(hi_w[j]), 0.0)
                max_cont_err = max(max_cont_err, err)
                if err > 1e-9 * max(1.0, abs(tv)) and o1_fail is None:
                    o1_fail = {"r": r, "t": t, "j": j, "truth": tv, "lo": float(lo_w[j]), "hi": float(hi_w[j]), "err": err}

        lo_eff = torch.where(cert_w, lo_w, torch.full_like(lo_w, float("-inf")))
        j_w = int(torch.argmax(lo_eff))
        w_chosen = j_w if float(lo_eff[j_w]) > 0.0 else None
        if w_chosen is not None and truths[w_chosen] <= 0.0:
            false_imp += 1
            if o1_fail is None:
                o1_fail = {"r": r, "t": t, "false_improvement": truths[w_chosen]}
        if w_chosen == st["chosen"]:
            agree_cnt += 1

        cert_sp = st["cert"]
        if t_star is None and bool((cert_sp & ~cert_w).any()):
            t_star = t
        both = cert_sp & cert_w
        ratios = []
        for j in torch.nonzero(both).flatten().tolist():
            w_sp = float(st["hi"][j] - st["lo"][j])
            w_ww = float(hi_w[j] - lo_w[j])
            if w_sp > 0.0:
                ratios.append(w_ww / w_sp)
        med_ratio = statistics.median(ratios) if ratios else None
        max_ratio = max(ratios) if ratios else None

        cond_H = None
        if st["chosen"] is not None:
            tu0 = time.perf_counter()
            a_idx, r_idx = add[st["chosen"]], rem[st["chosen"]]
            sel_idx = torch.cat((a_idx, r_idx))
            Y, X_Y = Z_all[:, sel_idx], X[:, sel_idx]
            J = torch.diag(torch.cat((torch.ones(r, dtype=torch.float64), -torch.ones(r, dtype=torch.float64))))
            H = J + Y.T @ X_Y
            B = Y.T @ X
            cond_H = float(torch.linalg.cond(H))
            M = torch.linalg.solve(H, B)
            X = X - X_Y @ M
            w_wall_loop += time.perf_counter() - tu0
            w[r_idx] = 0.0
            w[a_idx] = 1.0
            prod_factor *= 1.0 + float(torch.linalg.matrix_norm(M, ord=2))
            if r == 4 and t == 0:
                idx50 = torch.randperm(m, generator=torch.Generator().manual_seed(SEED_O2))[:50]
                w1_col = w.unsqueeze(1)
                X50 = X[:, idx50]
                E1_exp = Z_all[:, idx50] - (X50 + inv_s2 * (U @ (w1_col * (U.T @ X50))))
                E1_form = E0_all[:, idx50] - E0_all[:, sel_idx] @ M[:, idx50]
                diff_f = float((E1_exp - E1_form).norm("fro"))
                hm_f = float((Y @ J @ (H @ M[:, idx50] - B[:, idx50])).norm("fro"))
                o2_tol = 1e-8 * e0_frob + 1e-12
                o2_out = {"pass": diff_f <= o2_tol, "diff_frob": diff_f, "yj_hmb_frob": hm_f, "tol": o2_tol, "e0_frob": e0_frob}

        steps_out.append({
            "t": t, "cert_W": int(cert_w.sum()), "cert_SP": int(cert_sp.sum()),
            "med_width_ratio": med_ratio, "max_width_ratio": max_ratio,
            "agree_swap": w_chosen == st["chosen"], "e_frob": e_frob, "bound_357c": bound_c,
            "cond_H": cond_H, "b_min": b_min, "cum_mv_W": w_cum_mv, "cum_mv_SP": sp_cum_mv,
        })

    row = {"r": r, "steps": len(steps_out), "accepted_swaps": sp["accepted_swaps"], "cg0_iters": cg0,
           "t_star": t_star, "agree_count": agree_cnt, "false_improvements": false_imp,
           "max_containment_err": max_cont_err, "o1_fail": o1_fail,
           "o3_seq_match": o3_seq_match, "o3_mv_match": o3_mv_match,
           "sp_mv_first8": sum(sp_step_mv[:8]), "ref_2607_mv8": int(ref_2607["matvecs"]),
           "cum_mv_W": w_cum_mv, "cum_mv_SP": sp_cum_mv, "mv_ratio_W_over_SP": w_cum_mv / max(1, sp_cum_mv),
           "wall_W_sec": round(w_wall_setup + w_wall_loop, 4), "wall_SP_sec": round(sp_wall, 4),
           "per_step": steps_out}
    return row, o2_out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    mod = load_batch_probe()
    make_base = mod.load_make_base()
    U, w0, s2, _ = make_base("L2")
    ref_all = json.loads((ROOT / "reports/p8-l05-batch-swap-search/results.json").read_text(encoding="utf-8"))["rows"]

    rows, o2_out = [], None
    for r in (1, 4):
        ref_r = next(x for x in ref_all if x["base"] == "L2" and x["r"] == r and x["cg_tol"] == CG_TOL and x["method"] == "SP")
        row, o2_r = run_r(mod, U, w0, s2, r, ref_r)
        rows.append(row)
        if o2_r is not None:
            o2_out = o2_r
        last = row["per_step"][-1]
        print(f"L2 r={r}: steps={row['steps']} t*={row['t_star']} last_med_ratio={last['med_width_ratio']} "
              f"mv_W={row['cum_mv_W']} mv_SP={row['cum_mv_SP']} ratio={row['mv_ratio_W_over_SP']:.3f} "
              f"agree={row['agree_count']}/{row['steps']} O3=({row['o3_seq_match']},{row['o3_mv_match']})", flush=True)

    o1_ok = all(x["o1_fail"] is None and x["false_improvements"] == 0 for x in rows)
    o2_ok = bool(o2_out and o2_out["pass"])
    o3_ok = all(x["o3_seq_match"] and x["o3_mv_match"] for x in rows)
    o4_out = check_o4()
    o_all = o1_ok and o2_ok and o3_ok and o4_out["pass"]

    if o_all and all(x["t_star"] is None and (x["per_step"][-1]["med_width_ratio"] or 9e9) <= 2.0
                     and x["cum_mv_W"] <= 0.5 * x["cum_mv_SP"] for x in rows):
        decision = "REUSE-357-GO"
    elif o_all and any(x["t_star"] is not None for x in rows):
        decision = "REUSE-357-DRIFT"
    elif o_all and all(x["t_star"] is None for x in rows) and any(x["cum_mv_W"] > 0.5 * x["cum_mv_SP"] for x in rows):
        decision = "REUSE-357-NO-SAVING"
    else:
        decision = "NO-GO"

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = {
        "git_sha": sha,
        "host": {"os": platform.platform(), "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "python": sys.version.split()[0], "torch": torch.__version__},
        "wall_sec": round(time.perf_counter() - t0, 4), "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"precond": SEED_PREC, "o2_cols": SEED_O2, "candidates": "200000 + 10000*1 + 1000*r + t"},
        "oracles": {"O1": o1_ok, "O1_max_err": max(x["max_containment_err"] for x in rows),
                    "O2": o2_ok, "O2_detail": o2_out, "O3": o3_ok, "O4": o4_out["pass"], "O4_detail": o4_out},
        "decision": decision, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} O1={o1_ok} O2={o2_ok} O3={o3_ok} O4={o4_out['pass']} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
