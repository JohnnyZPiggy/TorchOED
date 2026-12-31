"""P8 / L05 probe: library adaptive Lanczos path (no reorth.) vs #2527 DGKS (#2562)."""
from __future__ import annotations

import importlib.util, json, math, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.sensor import _lanczos_logdet_quad_counts

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("r2527", ROOT / "reports/p8-l05-radau-brackets/probe.py")
_r2527 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_r2527)
make_base = _r2527.make_base
EPS_LIST, N_NEIGHBORS, N_PROBES, PROBE_SEED = _r2527.EPS_LIST, _r2527.N_NEIGHBORS, _r2527.N_PROBES, _r2527.PROBE_SEED


def run_lib_per_probe(U_S: torch.Tensor, ones: torch.Tensor, inv_s2: float, Z: torch.Tensor,
                      n: int, lam: float, eta: float):
    lo_b, hi_b, mv_b = _lanczos_logdet_quad_counts(U_S, ones, inv_s2, Z, lanczos_steps=n, Lam=lam, quad_tol=eta / n)
    steps, stalled = [], 0
    for p in range(Z.shape[1]):
        lp, hp, kp = _lanczos_logdet_quad_counts(U_S, ones, inv_s2, Z[:, p : p + 1], lanczos_steps=n, Lam=lam, quad_tol=eta / n)
        steps.append(int(kp))
        if kp == n:
            w_p = float(hp[0] - lp[0])
            tol_p = 1e-12 * max(1.0, abs(float(lp[0])), abs(float(hp[0])))
            if not (math.isfinite(w_p) and w_p <= eta + tol_p):
                stalled += 1
    return lo_b, hi_b, int(mv_b), steps, stalled


def check_comp(lo: torch.Tensor, hi: torch.Tensor, eta: float) -> tuple[int, int]:
    nf_unord = w_fail = 0
    for a, b in zip(lo.tolist(), hi.tolist()):
        if not (math.isfinite(a) and math.isfinite(b)):
            nf_unord += 1; w_fail += 1; continue
        tol = 1e-12 * max(1.0, abs(a), abs(b))
        if a > b + tol:
            nf_unord += 1
        if (b - a) > eta + tol:
            w_fail += 1
    return nf_unord, w_fail


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    ref_data = json.loads((ROOT / "reports/p8-l05-radau-brackets/results.json").read_text(encoding="utf-8"))
    ref_mv = {(r["base"], r["eps"]): int(r["matvecs_adaptive"]) for r in ref_data["rows"]}
    rows = []

    for f_idx, bname in enumerate(("B1", "B2", "L1", "L2")):
        U, w0, s2, r_list = make_base(bname)
        n, m, inv_s2 = U.shape[0], U.shape[1], 1.0 / s2
        k_sel, q_idx = int(w0.sum()), r_list.index(4)
        sel, unsel = torch.nonzero(w0).flatten(), torch.nonzero(w0 == 0).flatten()
        ones = torch.ones(k_sel, dtype=torch.float64)
        col_n2 = U.square().sum(dim=0)
        U_A = U[:, sel]
        lam_A = inv_s2 * float((w0 * col_n2).sum())
        ev_A, V_A = torch.linalg.eigh(inv_s2 * (U_A @ U_A.T))
        Z = torch.randint(0, 2, (n, N_PROBES), generator=torch.Generator().manual_seed(PROBE_SEED), dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        truth_A = ((V_A.T @ Z).square() * torch.log1p(ev_A.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)

        A_res = {}
        for eps in EPS_LIST:
            eta = eps / 16.0
            lo_A, hi_A, mv_A, st_A, stl_A = run_lib_per_probe(U_A, ones, inv_s2, Z, n, lam_A, eta)
            nf_A, wf_A = check_comp(lo_A, hi_A, eta)
            A_res[eps] = (lo_A, hi_A, mv_A, st_A, stl_A, nf_A, wf_A)

        acc = {eps: {"mv_Q": 0, "steps": [], "stalled_Q": 0, "cont_viol": 0, "max_margin": 0.0,
                     "comp_nf": 0, "comp_wfail": 0, "pair_nf": 0, "pair_wfail": 0, "max_width": 0.0}
               for eps in EPS_LIST}

        for j in range(1, N_NEIGHBORS + 1):
            g = torch.Generator().manual_seed(100000 + 10000 * f_idx + 1000 * q_idx + j)
            out_i, in_i = sel[torch.randperm(k_sel, generator=g)[:4]], unsel[torch.randperm(m - k_sel, generator=g)[:4]]
            wj = w0.clone(); wj[out_i] = 0.0; wj[in_i] = 1.0
            U_Q = U[:, torch.nonzero(wj).flatten()]
            lam_Q = inv_s2 * float((wj * col_n2).sum())
            ev_Q, V_Q = torch.linalg.eigh(inv_s2 * (U_Q @ U_Q.T))
            truth_Q = ((V_Q.T @ Z).square() * torch.log1p(ev_Q.clamp_min(0.0)).unsqueeze(1)).sum(dim=0)

            for eps in EPS_LIST:
                eta = eps / 16.0
                lo_A, hi_A, _, _, _, _, _ = A_res[eps]
                lo_Q, hi_Q, mv_Q, st_Q, stl_Q = run_lib_per_probe(U_Q, ones, inv_s2, Z, n, lam_Q, eta)
                nf_Q, wf_Q = check_comp(lo_Q, hi_Q, eta)
                st = acc[eps]
                st["mv_Q"] += mv_Q; st["steps"].extend(st_Q); st["stalled_Q"] += stl_Q
                st["comp_nf"] += nf_Q; st["comp_wfail"] += wf_Q
                for p in range(N_PROBES):
                    t_diff = float(truth_Q[p] - truth_A[p])
                    plo, phi = float(lo_Q[p] - hi_A[p]), float(hi_Q[p] - lo_A[p])
                    if not (math.isfinite(plo) and math.isfinite(phi)):
                        st["pair_nf"] += 1; st["pair_wfail"] += 1; st["cont_viol"] += 1; continue
                    p_width = phi - plo
                    st["max_width"] = max(st["max_width"], p_width)
                    wtol = 1e-12 * max(1.0, abs(plo), abs(phi))
                    if plo > phi + wtol:
                        st["pair_nf"] += 1
                    if p_width > 2.0 * eta + wtol:
                        st["pair_wfail"] += 1
                    ctol = 1e-9 * max(1.0, abs(t_diff))
                    st["max_margin"] = max(st["max_margin"], plo - t_diff, t_diff - phi)
                    if t_diff < plo - ctol or t_diff > phi + ctol:
                        st["cont_viol"] += 1

        for eps in EPS_LIST:
            _, _, mv_A, st_A, stl_A, nf_A, wf_A = A_res[eps]
            st = acc[eps]
            prim_mv = N_NEIGHBORS * mv_A + st["mv_Q"]
            cached_mv = mv_A + st["mv_Q"]
            ref = ref_mv[(bname, eps)]
            ratio = prim_mv / ref
            all_steps = st_A * N_NEIGHBORS + st["steps"]
            comp_wfail_tot = N_NEIGHBORS * wf_A + st["comp_wfail"]
            comp_nf_tot = N_NEIGHBORS * nf_A + st["comp_nf"]
            row_pass = (st["cont_viol"] == 0 and comp_nf_tot == 0 and st["pair_nf"] == 0
                        and comp_wfail_tot == 0 and st["pair_wfail"] == 0 and ratio <= 1.25)
            fails = []
            if st["cont_viol"] > 0: fails.append("containment")
            if comp_nf_tot > 0 or st["pair_nf"] > 0: fails.append("nonfinite/unordered")
            if comp_wfail_tot > 0 or st["pair_wfail"] > 0: fails.append("width")
            if ratio > 1.25: fails.append("count")
            rows.append({
                "base": bname, "eps": eps, "n": n, "eta": eps / 16.0,
                "matvecs_A_16": mv_A, "matvecs_Q_sum": st["mv_Q"],
                "matvecs_primary": prim_mv, "matvecs_cached": cached_mv, "matvecs_ref_2527": ref,
                "ratio_primary_to_2527": ratio, "ratio_cached_to_2527": cached_mv / ref,
                "steps_median": statistics.median(all_steps), "steps_max": max(all_steps),
                "cap_stalled_A": stl_A, "cap_stalled_Q": st["stalled_Q"],
                "containment_violations": st["cont_viol"], "max_containment_margin": st["max_margin"],
                "comp_nonfinite_unordered": comp_nf_tot, "comp_width_failures": comp_wfail_tot,
                "pair_nonfinite_unordered": st["pair_nf"], "pair_width_failures": st["pair_wfail"],
                "max_pair_width": st["max_width"], "row_pass": row_pass, "failure_types": fails,
            })
            print(f"{bname} eps={eps}: prim={prim_mv} ref={ref} ratio={ratio:.4f} cont={st['cont_viol']} wfail=({comp_wfail_tot},{st['pair_wfail']}) stall=({stl_A},{st['stalled_Q']}) med/max={rows[-1]['steps_median']}/{rows[-1]['steps_max']}", flush=True)

    failing = [{"base": r["base"], "eps": r["eps"], "failure_types": r["failure_types"]} for r in rows if not r["row_pass"]]
    decision = "LIBRARY-GO" if not failing else "LIBRARY-REORTH-NEEDED"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "seeds": {"probes": PROBE_SEED, "swaps": "100000 + 10000*f + 1000*q + j (r=4, j=1..49)"},
        "tolerances": {"containment": "1e-9 * max(1, |truth|)", "width_and_order": "1e-12 * max(1, |lo|, |hi|)"},
        "decision": decision, "failing_rows": failing, "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} failing={failing} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
