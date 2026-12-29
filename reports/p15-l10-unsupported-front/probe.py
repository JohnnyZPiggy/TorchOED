"""P15 / L10 research probe: §271(c) integer-front tolerance vs true coverage incl. unsupported designs."""
from __future__ import annotations
import json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.compound import compound_design, integer_front_bound, round_compound_design

LAMS = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
LAMS_FINE = torch.linspace(0.0, 1.0, 1001, dtype=torch.float64)
O1_GATE = {"cont": -1.3770159551759577, 3: -1.4168693728155161, 4: -1.3862943611198906,
           5: -1.4271476860285148, 8: -1.3862943611198906}


def compositions(m: int, n: int):
    if m == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in compositions(m - 1, n - i):
            yield (i,) + rest


def enum_nrun(F: torch.Tensor, n: int):
    m, p = F.shape
    ks = torch.tensor(list(compositions(m, n)), dtype=torch.float64)
    ws = ks / float(n)
    M = torch.einsum("bm,mp,mq->bpq", ws, F, F)
    M = 0.5 * (M + M.transpose(-1, -2))
    ev = torch.linalg.eigvalsh(M)
    ok = ev[:, 0] > 1e-12
    M_ok = M[ok]
    if M_ok.shape[0] == 0:
        return torch.empty((0, 2), dtype=torch.float64), torch.empty((0, 2), dtype=torch.float64), 0
    ell_d = torch.linalg.slogdet(M_ok).logabsdet / float(p)
    ell_a = -torch.linalg.inv(M_ok).diagonal(dim1=-2, dim2=-1).sum(-1).log()
    objs = torch.stack([ell_d, ell_a], dim=1)
    pts = sorted([(float(objs[i, 0]), float(objs[i, 1])) for i in range(objs.shape[0])], key=lambda t: (-t[0], -t[1]))
    nd, best_y = [], -float("inf")
    for x, y in pts:
        if y > best_y + 1e-12:
            nd.append((x, y))
            best_y = y
    nd.reverse()
    nd_t = torch.tensor(nd, dtype=torch.float64)
    # Unsupported: maximizes no weighted sum over LAMS_FINE
    scores = LAMS_FINE[:, None] * nd_t[None, :, 0] + (1.0 - LAMS_FINE)[:, None] * nd_t[None, :, 1]
    is_supp = (scores >= scores.max(dim=1, keepdim=True).values - 1e-12).any(dim=0)
    n_unsupp = int((~is_supp).sum())
    return objs, nd_t, n_unsupp


def own_delta(r_pts: torch.Tensor, lams: torch.Tensor, ups: torch.Tensor) -> float:
    pts = sorted([(float(r_pts[i, 0]), float(r_pts[i, 1])) for i in range(r_pts.shape[0])], key=lambda t: (-t[0], -t[1]))
    nd, best_y = [], -float("inf")
    for x, y in pts:
        if y > best_y:
            nd.append((x, y))
            best_y = y
    nd.reverse()
    K = len(nd)
    best = -float("inf")
    for j in range(K + 1):
        r1 = float("-inf") if j == 0 else nd[j - 1][0]
        r2 = float("-inf") if j == K else nd[j][1]
        c = min(float(u) - (0.0 if float(l1) == 0.0 else (float("-inf") if j == 0 else float(l1) * r1))
                - (0.0 if float(l1) == 1.0 else (float("-inf") if j == K else (1.0 - float(l1)) * r2))
                for l1, u in zip(lams, ups))
        best = max(best, c)
    return max(0.0, best)


def eval_instance(F: torch.Tensor, n: int):
    sols = [compound_design(F, (float(l1), 1.0 - float(l1), 0.0), tol=1e-10) for l1 in LAMS]
    ups = torch.tensor([float(l1) * float(s["objectives"][0]) + (1.0 - float(l1)) * float(s["objectives"][1]) + float(s["gap"])
                        for l1, s in zip(LAMS, sols)], dtype=torch.float64)
    r_list, round_errs = [], 0
    for l1, s in zip(LAMS, sols):
        try:
            rd = round_compound_design(F, s["weights"], n, (float(l1), 1.0 - float(l1), 0.0), float(s["gap"]))
            r_list.append(rd["objectives"][:2])
        except Exception:
            round_errs += 1
    objs, nd_t, n_unsupp = enum_nrun(F, n)
    if not r_list:
        return {"n": n, "n_designs": int(objs.shape[0]), "n_nd": int(nd_t.shape[0]), "n_unsupp": n_unsupp,
                "round_errs": round_errs, "delta": None, "delta_true": None, "d_eff": None, "ratio": None, "o3_err": None}
    r_t = torch.stack(r_list, dim=0)
    lib_d = float(integer_front_bound(r_t, LAMS, ups)["delta"])
    my_d = own_delta(r_t, LAMS, ups)
    # delta_true over all nonsingular n-run designs; d_eff over ND
    diff_all = torch.clamp(objs[:, None, :] - r_t[None, :, :], min=0.0).amax(dim=-1).amin(dim=-1)
    d_true = float(diff_all.max())
    diff_nd = torch.clamp(nd_t[:, None, :] - r_t[None, :, :], min=0.0).amax(dim=-1).amin(dim=-1)
    d_eff = float(diff_nd.max())
    ratio = (lib_d / d_true) if d_true > 1e-15 else (1.0 if lib_d <= 1e-15 else float("inf"))
    return {"n": n, "n_designs": int(objs.shape[0]), "n_nd": int(nd_t.shape[0]), "n_unsupp": n_unsupp,
            "round_errs": round_errs, "delta": lib_d, "delta_true": d_true, "d_eff": d_eff,
            "ratio": ratio, "o2_slack": lib_d - d_true, "o3_err": abs(lib_d - my_d)}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    xs = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    F1 = torch.stack([torch.ones_like(xs), xs, xs * xs], dim=1)
    # O1: §271(e) oracle
    s_half = compound_design(F1, (0.5, 0.5, 0.0), tol=1e-12)
    phi_cont = 0.5 * float(s_half["objectives"][0] + s_half["objectives"][1])
    o1_errs = {"cont": abs(phi_cont - O1_GATE["cont"])}
    for n in (3, 4, 5, 8):
        rd = round_compound_design(F1, s_half["weights"], n, (0.5, 0.5, 0.0), float(s_half["gap"]))
        o1_errs[str(n)] = abs(float(rd["value"]) - O1_GATE[n])
    o1_max = max(o1_errs.values())

    f1_res = {str(n): eval_instance(F1, n) for n in (3, 4, 5, 8)}
    f2_res = {}
    for n in (4, 6):
        rows = [eval_instance(torch.randn(6, 3, generator=torch.Generator().manual_seed(7100 + i), dtype=torch.float64), n)
                for i in range(50)]
        ok_rows = [r for r in rows if r["delta"] is not None]
        ratios = [r["ratio"] for r in ok_rows]
        fin = [x for x in ratios if math.isfinite(x)]
        mid = len(ok_rows) // 2
        f2_res[str(n)] = {
            "count": len(rows), "rounded_ok": len(ok_rows), "round_failed_all": len(rows) - len(ok_rows),
            "mean_designs": sum(r["n_designs"] for r in rows) / len(rows),
            "mean_nd": sum(r["n_nd"] for r in rows) / len(rows),
            "mean_unsupp": sum(r["n_unsupp"] for r in rows) / len(rows),
            "total_unsupp": sum(r["n_unsupp"] for r in rows),
            "median_delta": sorted(r["delta"] for r in ok_rows)[mid] if ok_rows else None,
            "median_delta_true": sorted(r["delta_true"] for r in ok_rows)[mid] if ok_rows else None,
            "median_d_eff": sorted(r["d_eff"] for r in ok_rows)[mid] if ok_rows else None,
            "median_ratio": sorted(ratios)[mid] if ok_rows else None,
            "max_finite_ratio": max(fin) if fin else None,
            "inf_ratio_count": sum(1 for x in ratios if not math.isfinite(x)),
            "ratio_ge_3_count": sum(1 for x in ratios if x >= 3.0),
            "o2_min_slack": min(r["o2_slack"] for r in ok_rows) if ok_rows else None,
            "o3_max_err": max(r["o3_err"] for r in ok_rows) if ok_rows else None,
        }
    F3 = torch.cat([F1, F1[2:3]], dim=0)
    f3_res = eval_instance(F3, 3)

    o2_min = min([r["o2_slack"] for r in f1_res.values()] + [v["o2_min_slack"] for v in f2_res.values() if v["o2_min_slack"] is not None])
    o3_max = max([r["o3_err"] for r in f1_res.values()] + [v["o3_max_err"] for v in f2_res.values() if v["o3_max_err"] is not None])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {"git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
           "cpu_sec": round(time.process_time() - c0, 4),
           "oracles": {"O1_max_err": o1_max, "O1": o1_max <= 1e-12, "O2_min_slack": o2_min, "O2": o2_min >= -1e-12,
                       "O3_max_err": o3_max, "O3": o3_max <= 1e-12},
           "F1": f1_res, "F2": f2_res, "F3": f3_res}
    lines = ["{", f'  "git_sha": {json.dumps(sha)},', f'  "host": {json.dumps(host)},',
             f'  "wall_sec": {out["wall_sec"]},', f'  "cpu_sec": {out["cpu_sec"]},',
             f'  "oracles": {json.dumps(out["oracles"])},', f'  "F1": {json.dumps(f1_res)},',
             f'  "F2": {json.dumps(f2_res)},', f'  "F3": {json.dumps(f3_res)}', "}"]
    Path(__file__).with_name("results.json").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done wall={out['wall_sec']}s cpu={out['cpu_sec']}s oracles={out['oracles']}")


if __name__ == "__main__":
    main()
