"""Combined 600-cell certified regret-ratio table + targeted 2^18 §330 re-run (#2356)."""
from __future__ import annotations
import importlib.util, json, platform, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]
_sp = importlib.util.spec_from_file_location("s330_run", REPO_ROOT / "reports/s-rq2-small-n-cert4/run.py")
cert4 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(cert4)
s326 = cert4.s326
OUT_DIR = Path(__file__).resolve().parent
SOURCES = ("cert", "cert2", "cert3", "cert4", "cert5")
D2_BUDGET = 1 << 18


def _key(r: dict) -> tuple:
    return (int(r["family"]), int(r["T"]), int(r["d"]), float(r["p"]), int(r["N"]))


def _stats(vals: list[float]) -> dict[str, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    q = torch.quantile(t, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
    return {"n": len(vals), "min": float(t.min()), "q25": float(q[0]), "median": float(q[1]), "q75": float(q[2])}


def _group_stats(rows: list[dict], field: str) -> dict:
    by_D = {str(d): _stats([r[field] for r in rows if r["D"] == d]) for d in sorted({r["D"] for r in rows})}
    ps = sorted({r["p"] for r in rows})
    by_p = {f"{p:.6g}": _stats([r[field] for r in rows if r["p"] == p]) for p in ps}
    return {"all": _stats([r[field] for r in rows]), "by_D": by_D, "by_p": by_p}


def _rerun_cell(r: dict, fam_cache: dict, enc_cache: dict) -> dict:
    t0_w, t0_c, e0 = time.perf_counter(), time.process_time(), cert4._EMPTY
    fam, T, d, p, N = _key(r)
    fkey = (fam, T, d)
    if fkey not in fam_cache:
        covs, lam = s326.gmod._build_family_covs(*fkey)
        kl_t, c_b_t = s326._pairwise_divergences(covs, 0.5)
        fam_cache[fkey] = (covs, lam, kl_t, c_b_t)
    covs, lam, kl_t, c_b_t = fam_cache[fkey]
    prior = torch.tensor([1.0 - 2.0 * p, p, p], dtype=torch.float64)
    log_pi = prior.log()
    H = float(-(prior * log_pi).sum().item())
    n_L_t = tuple(int(x) for x in r["n_L"])
    b_res = s326.graph_information_bounds(covs, prior, torch.tensor(n_L_t, dtype=torch.float64))
    g_up, L_pi = float(b_res["global_upper"].item()), float(b_res["lower"].item())
    w_pair = (2.0 * prior[:, None] * prior[None, :] / (prior[:, None] + prior[None, :])).fill_diagonal_(0.0)
    best_hi, best_hi_src, nL_pair_lo, nL_enc_lo, encs = -1.0, "H", 0.0, 0.0, []
    for alloc in s326._allocs(T, N):
        nt = torch.tensor(alloc, dtype=torch.float64)
        kl = torch.einsum("klt,t->kl", kl_t, nt)
        cb = torch.einsum("klt,t->kl", c_b_t, nt)
        F_n = float(-(prior * torch.logsumexp(log_pi[None, :] - kl, dim=1)).sum().item())
        U_ref = float((prior[:, None] * kl).sum(dim=0).min().item())
        p_lo = float((w_pair * (1.0 - torch.exp(-cb)).square()).max().item())
        ekey = (fam, T, d, p, alloc, D2_BUDGET)
        if ekey not in enc_cache:
            enc_cache[ekey] = cert4._enclose_track(s326._diag_for_alloc(lam, alloc), prior, H, p_lo, D2_BUDGET)
        ilo, ihi, nc, rw, _, tight, _, _ = enc_cache[ekey]
        encs.append({"alloc": list(alloc), "I_lo": ilo, "I_hi": ihi, "cells": nc, "rel_width": rw,
                     "hit_budget": nc >= D2_BUDGET, "tightest_330": tight, "tightest_330_frac": tight / nc if nc else 0.0})
        cands = {"H": H, "F": F_n, "U_ref": U_ref, "enclosure": ihi}
        if alloc == n_L_t:
            nL_pair_lo, nL_enc_lo = p_lo, ilo
        src_hi = min(cands, key=cands.get)
        if cands[src_hi] > best_hi:
            best_hi, best_hi_src = cands[src_hi], src_hi
    lo_cands = {"L_pi": L_pi, "pair_b": nL_pair_lo, "enclosure": nL_enc_lo}
    src_lo = max(lo_cands, key=lo_cands.get)
    hi_src = "global_upper" if g_up < best_hi else best_hi_src
    u_final = min(g_up, best_hi)
    rho_new = lo_cands[src_lo] / u_final if u_final > 0.0 else 1.0
    tot_nc = sum(e["cells"] for e in encs)
    tot_ti = sum(e["tightest_330"] for e in encs)
    return {"family": fam, "T": T, "d": d, "p": p, "N": N, "n_L": list(n_L_t), "r_hat": r["r_hat"], "se_r": r["se_r"],
            "rho_comb": r["rho_comb"], "comb_src": r["comb_src"], "rho_new": rho_new, "lo_src": src_lo, "hi_src": hi_src,
            "n_encs": len(encs), "budget_hits": sum(e["hit_budget"] for e in encs), "total_cells": tot_nc,
            "tightest_330_cells": tot_ti, "tightest_330_frac": tot_ti / tot_nc if tot_nc else 0.0,
            "empty_intersections": cert4._EMPTY - e0, "wall_s": time.perf_counter() - t0_w, "cpu_s": time.process_time() - t0_c, "enclosures": encs}


def main() -> None:
    torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    maps = {n: {_key(r): r for r in json.loads((REPO_ROOT / f"reports/s-rq2-small-n-{n}/results.json").read_text(encoding="utf-8"))["rows"]} for n in SOURCES}
    keys = sorted(maps["cert"].keys())
    assert len(keys) == 600 and all(set(maps[n]) == set(keys) for n in SOURCES)
    for n in SOURCES[1:]:
        assert all(abs(maps[n][k]["r_hat"] - maps["cert"][k]["r_hat"]) <= 1e-12 for k in keys)
    src_counts, rows = {n: 0 for n in SOURCES}, []
    for k in keys:
        best_n = max(SOURCES, key=lambda n: maps[n][k]["rho_cert"])
        src_counts[best_n] += 1
        r0, rb = maps["cert"][k], maps[best_n][k]
        rho_c, r_hat = float(rb["rho_cert"]), float(r0["r_hat"])
        rows.append({"family": k[0], "T": k[1], "d": k[2], "p": k[3], "N": k[4], "D": int(r0["D"]), "n_L": r0["n_L"],
                     "r_hat": r_hat, "se_r": float(r0["se_r"]), "rho_comb": rho_c, "comb_src": best_n,
                     "comb_over_r": rho_c / r_hat if r_hat > 0.0 else 1.0, "rho_final": rho_c, "final_src": best_n,
                     "final_over_r": rho_c / r_hat if r_hat > 0.0 else 1.0, "lo_src": rb["lo_src"], "hi_src": rb["hi_src"]})
    cand_d2 = sorted([r for r in rows if r["D"] == 2], key=lambda r: (r["comb_over_r"], _key(r)))[:20]
    fam_cache, enc_cache, reruns, target_n, reduced = {}, {}, [], 20, False
    for idx, r in enumerate(cand_d2):
        if idx >= target_n:
            break
        rec = _rerun_cell(r, fam_cache, enc_cache)
        reruns.append(rec)
        print(f"[rerun {idx+1}/{target_n}] {_key(r)} rho {rec['rho_comb']:.6f}->{rec['rho_new']:.6f} tight={rec['tightest_330_frac']:.3f} cpu={rec['cpu_s']:.1f}s", flush=True)
        if idx == 1 and (sum(x["cpu_s"] for x in reruns) * 10.0) > 1500.0:
            target_n, reduced = 10, True
            print(f"[guard] projected > 25 min CPU; reducing to worst 10 cells", flush=True)
    rmap = {_key(x): x for x in reruns}
    for r in rows:
        if (k := _key(r)) in rmap and rmap[k]["rho_new"] > r["rho_comb"]:
            r["rho_final"], r["final_src"] = rmap[k]["rho_new"], "cert6"
            r["final_over_r"] = r["rho_final"] / r["r_hat"] if r["r_hat"] > 0.0 else 1.0
            r["lo_src"], r["hi_src"] = rmap[k]["lo_src"], rmap[k]["hi_src"]
    comb_st, final_st = _group_stats(rows, "comb_over_r"), _group_stats(rows, "final_over_r")
    tot_nc = sum(x["total_cells"] for x in reruns)
    tot_ti = sum(x["tightest_330_cells"] for x in reruns)
    tight_frac = tot_ti / tot_nc if tot_nc else 0.0
    empty_tot = sum(x["empty_intersections"] for x in reruns)
    p3_ok = sum(1 for r in rows if r["rho_final"] <= r["r_hat"] + 3.0 * r["se_r"])
    preds = {"P1": comb_st["all"]["min"] >= 0.40,
             "P2": final_st["all"]["min"] >= 0.45 and final_st["all"]["median"] >= 0.90,
             "P3": p3_ok == 600 and empty_tot == 0,
             "P4": tight_frac >= 0.20}
    out = {"issue": 2356, "git_sha": s326.gmod._git_sha(REPO_ROOT), "d2_budget": D2_BUDGET, "cmd": " ".join(sys.argv),
           "env": {"cpu_model": cert4._cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1},
           "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
           "source_counts_comb": src_counts, "source_counts_final": {s: sum(1 for r in rows if r["final_src"] == s) for s in (*SOURCES, "cert6")},
           "rerun_count": len(reruns), "reduced_to_10": reduced, "rerun_total_cells": tot_nc, "rerun_tightest_330_cells": tot_ti,
           "rerun_tightest_330_frac": tight_frac, "rerun_empty_intersections": empty_tot, "p3_cells_ok": p3_ok,
           "predictions": preds, "stats_comb": comb_st, "stats_final": final_st, "reruns": reruns, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDS:", preds, f"min_comb={comb_st['all']['min']:.6f} min_fin={final_st['all']['min']:.6f} med_fin={final_st['all']['median']:.6f} tight={tight_frac:.4f} wall={out['total_wall_s']:.1f}s cpu={out['total_cpu_s']:.1f}s")


if __name__ == "__main__":
    main()
