"""P15 / L10 probe: gate §347 integer-aware branching certificate below the hull floor (#2568)."""
from __future__ import annotations

import importlib.util, json, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torchoed.solvers.compound import integer_front_bound

ROOT = Path(__file__).resolve().parents[2]
LAMS_41 = torch.linspace(0.0, 1.0, 41, dtype=torch.float64)
MAX_FW_ITERS, FW_TOL, BISECT_TOL = 3000, 1e-9, 1e-7


def load_mod(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def branch_tuples(s: int, n: int) -> list[tuple[int, ...]]:
    if s == 0: return [()]
    if s == 1: return [(c0,) for c0 in range(n + 1)]
    return [(c0, c1) for c0 in range(n + 1) for c1 in range(n - c0 + 1)]


def eval_phi_grad(F: torch.Tensor, eta: torch.Tensor, lam: torch.Tensor):
    p = float(F.shape[1])
    M = torch.einsum("blm,mp,mq->blpq", eta, F, F)
    M = 0.5 * (M + M.transpose(-1, -2))
    Lchol, info = torch.linalg.cholesky_ex(M)
    ok = info == 0
    if not bool(ok.all()):
        eye = torch.eye(F.shape[1], dtype=F.dtype, device=F.device)
        Lchol = torch.linalg.cholesky(torch.where(ok[..., None, None], M, eye))
    Minv = torch.cholesky_inverse(Lchol)
    FM = torch.einsum("mp,blpq->blmq", F, Minv)
    d, a = (FM * F[None, None, :, :]).sum(dim=-1), FM.square().sum(dim=-1)
    tr_minv = Minv.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    ell_1 = 2.0 * Lchol.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) / p
    phi = torch.where(ok, lam * ell_1 + (1.0 - lam) * (-tr_minv.log()), torch.full_like(ell_1, -float("inf")))
    grad = lam.unsqueeze(-1) * (d / p) + (1.0 - lam).unsqueeze(-1) * (a / tr_minv.unsqueeze(-1))
    return phi, grad, ok


def solve_branches_fw(F: torch.Tensor, n: int, s: int, branches: list[tuple[int, ...]],
                      parent_h: dict[tuple[int, ...], torch.Tensor] | None):
    m, p, L, lam = F.shape[0], F.shape[1], int(LAMS_41.numel()), LAMS_41.unsqueeze(0)
    h_map: dict[tuple[int, ...], torch.Tensor] = {}
    free_branches, free_etas, free_masses = [], [], []
    for c_b in branches:
        fm = 1.0 - sum(c_b) / float(n)
        eta0 = torch.zeros(m, dtype=torch.float64)
        for idx, c in enumerate(c_b): eta0[idx] = c / float(n)
        if fm <= 1e-15:
            M = (F * eta0[:, None]).T @ F; M = 0.5 * (M + M.T)
            if float(torch.linalg.eigvalsh(M)[0]) <= 1e-12:
                h_val = torch.full((L,), -float("inf"), dtype=torch.float64)
            else:
                e1 = float(torch.linalg.slogdet(M).logabsdet) / float(p)
                e2 = -float(torch.linalg.inv(M).diagonal().sum().log())
                h_val = LAMS_41 * e1 + (1.0 - LAMS_41) * e2
            h_map[c_b] = torch.minimum(h_val, parent_h[c_b[:-1]]) if parent_h is not None else h_val
        else:
            eta0[s:] = fm / float(m - s)
            free_branches.append(c_b); free_etas.append(eta0); free_masses.append(fm)
    if not free_branches:
        return h_map, 0, 0.0

    B = len(free_branches)
    eta = torch.stack(free_etas, dim=0).unsqueeze(1).expand(B, L, m).clone()
    fm_t = torch.tensor(free_masses, dtype=torch.float64)[:, None]
    active = torch.ones((B, L), dtype=torch.bool)
    best_h = torch.full((B, L), float("inf"), dtype=torch.float64)
    last_gap = torch.full((B, L), float("inf"), dtype=torch.float64)
    total_iters = 0
    for _ in range(MAX_FW_ITERS):
        phi, grad, _ = eval_phi_grad(F, eta, lam)
        g_free = grad[:, :, s:]
        best_j = torch.argmax(g_free, dim=-1)
        g_max = g_free.gather(-1, best_j.unsqueeze(-1)).squeeze(-1)
        gap = (fm_t * g_max - (g_free * eta[:, :, s:]).sum(dim=-1)).clamp_min(0.0)
        best_h = torch.minimum(best_h, phi + gap)
        last_gap = torch.where(active, gap, last_gap)
        active = active & (gap > FW_TOL)
        total_iters += int(active.sum().item())
        if not bool(active.any()): break
        d_vec = torch.zeros_like(eta); d_vec[:, :, s:] = -eta[:, :, s:]
        d_vec[:, :, s:].scatter_add_(-1, best_j.unsqueeze(-1), fm_t.unsqueeze(-1).expand(B, L, 1))
        lo, hi = torch.zeros((B, L), dtype=torch.float64), torch.ones((B, L), dtype=torch.float64)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            _, gm, okm = eval_phi_grad(F, eta + mid.unsqueeze(-1) * d_vec, lam)
            move_lo = okm & ((gm * d_vec).sum(dim=-1) > 0.0)
            lo, hi = torch.where(move_lo, mid, lo), torch.where(move_lo, hi, mid)
        eta = eta + torch.where(active, lo, torch.zeros_like(lo)).unsqueeze(-1) * d_vec

    for bi, c_b in enumerate(free_branches):
        h_map[c_b] = torch.minimum(best_h[bi], parent_h[c_b[:-1]]) if parent_h is not None else best_h[bi]
    return h_map, total_iters, float(last_gap.max().item())


def eval_u_s(H_mat: torch.Tensor, tau: float) -> float:
    feas = H_mat[:, -1] >= tau
    if not bool(feas.any()): return -float("inf")
    lams = LAMS_41[:-1].unsqueeze(0)
    return float(((H_mat[feas, :-1] - lams * tau) / (1.0 - lams)).min(dim=1).values.max().item())


def nondom_sorted(r_pts: torch.Tensor) -> list[tuple[float, float]]:
    pts = sorted({(round(float(r_pts[i, 0]), 12), round(float(r_pts[i, 1]), 12), i) for i in range(r_pts.shape[0])},
                 key=lambda t: (-t[0], -t[1]))
    nd, best_y = [], -float("inf")
    for _, _, i in pts:
        x, y = float(r_pts[i, 0]), float(r_pts[i, 1])
        if y > best_y + 1e-12: nd.append((x, y)); best_y = y
    nd.sort(key=lambda t: t[0])
    return nd


def bisect_delta(nd_r: list[tuple[float, float]], H1: float, H2: float, u_fn, hi_init: float) -> float:
    def passes(delta: float) -> bool:
        if H2 > nd_r[0][1] + delta or H1 > nd_r[-1][0] + delta: return False
        return all(u_fn(nd_r[j][0] + delta) <= nd_r[j + 1][1] + delta for j in range(len(nd_r) - 1))
    lo, hi = 0.0, max(hi_init, 1e-7)
    while not passes(hi):
        hi *= 2.0
        if hi > 1e6: return hi
    while hi - lo > BISECT_TOL:
        mid = 0.5 * (lo + hi)
        if passes(mid): hi = mid
        else: lo = mid
    return hi


def summarize(rows: list[dict]) -> dict:
    out: dict = {"count": len(rows)}
    for s in (0, 1, 2):
        out[f"median_delta_{s}"] = statistics.median(r[f"delta_{s}"] for r in rows)
        out[f"median_ratio_hull_{s}"] = statistics.median(r[f"delta_{s}"] / r["delta_hull"] for r in rows)
        out[f"median_ratio_true_{s}"] = statistics.median(
            (r[f"delta_{s}"] / r["delta_true"]) if r["delta_true"] > 0 else float("inf") for r in rows)
        out[f"median_fw_iters_{s}"] = statistics.median(r[f"fw_iters_{s}"] for r in rows)
        out[f"median_wall_{s}"] = statistics.median(r[f"wall_{s}"] for r in rows)
    for k in ("delta_b", "delta_hull", "delta_true"):
        out[f"median_{k}"] = statistics.median(r[k] for r in rows)
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    p2526 = load_mod("reports/p15-l10-local-exchange/probe.py", "p2526_probe")
    p2535 = load_mod("reports/p15-l10-certificate-limit/probe.py", "p2535_probe")
    ref = json.loads((ROOT / "reports/p15-l10-local-exchange/results.json").read_text(encoding="utf-8"))
    open_keys = {(r["family"], r["idx"], r["n"]) for r in ref["per_instance"]}
    by_fam: dict[str, list[dict]] = {"F2_n4": [], "F2_n6": [], "F4_n5": [], "F4_n7": []}
    rows, o2_rows = [], []
    o1_min_slack, o3_max_viol, max_fw_gap, o1_fail, o3_fail = float("inf"), 0.0, 0.0, None, None

    for fam, seed0, ns in (("F2", 7100, (4, 6)), ("F4", 7200, (5, 7))):
        for i in range(50):
            open_ns = [n for n in ns if (fam, i, n) in open_keys]
            if not open_ns: continue
            F = torch.randn(6, 3, generator=torch.Generator().manual_seed(seed0 + i), dtype=torch.float64)
            for n in open_ns:
                objs = p2526.enum_nrun(F, n)
                rO_list, u_int_list = [], []
                for l1_t in p2535.LAMS_0:
                    l1 = float(l1_t); phis = l1 * objs[:, 0] + (1.0 - l1) * objs[:, 1]
                    best_i, _, _ = p2526.pick_nondominated_opt(objs, phis, l1)
                    rO_list.append(objs[best_i]); u_int_list.append(float(phis.max().item()))
                rO, u_int = torch.stack(rO_list), torch.tensor(u_int_list, dtype=torch.float64)
                delta_b = float(integer_front_bound(rO, p2535.LAMS_0, u_int)["delta"])
                delta_hull, _ = p2535.extreme_hull_edge_gap(objs, p2526)
                delta_true = p2526.covering_gap(objs, rO)
                nd_r = nondom_sorted(rO)

                row: dict = {"family": fam, "idx": i, "n": n, "delta_b": delta_b,
                             "delta_hull": delta_hull, "delta_true": delta_true}
                parent_h = None
                for s in (0, 1, 2):
                    ts = time.perf_counter()
                    brs = branch_tuples(s, n)
                    h_map, fw_it, fgap = solve_branches_fw(F, n, s, brs, parent_h)
                    max_fw_gap = max(max_fw_gap, fgap)
                    H_mat = torch.stack([h_map[b] for b in brs], dim=0)
                    H2, H1 = float(H_mat[:, 0].max().item()), float(H_mat[:, -1].max().item())
                    d_raw = bisect_delta(nd_r, H1, H2, lambda tau, Hm=H_mat: eval_u_s(Hm, tau), delta_b)
                    d_cert = min(d_raw, delta_b)
                    row.update({f"delta_{s}_raw": d_raw, f"delta_{s}": d_cert, f"branches_{s}": len(brs),
                                f"fw_iters_{s}": fw_it, f"wall_{s}": round(time.perf_counter() - ts, 4)})
                    parent_h = h_map
                    sl = d_cert - delta_true
                    if sl < o1_min_slack: o1_min_slack = sl
                    if sl < -1e-9 and o1_fail is None: o1_fail = {"family": fam, "idx": i, "n": n, "s": s, "slack": sl}

                v1, v2 = row["delta_2"] - row["delta_1"], row["delta_1"] - row["delta_0"]
                o3_max_viol = max(o3_max_viol, v1, v2)
                if (v1 > 1e-9 or v2 > 1e-9) and o3_fail is None:
                    o3_fail = {"family": fam, "idx": i, "n": n, "v21": v1, "v10": v2}
                if len(o2_rows) < 10:
                    H1_ex, H2_ex = float(objs[:, 0].max().item()), float(objs[:, 1].max().item())
                    def u_star(tau: float, ob=objs) -> float:
                        m_ok = ob[:, 0] >= tau
                        return float(ob[m_ok, 1].max().item()) if bool(m_ok.any()) else -float("inf")
                    d6 = bisect_delta(nd_r, H1_ex, H2_ex, u_star, delta_b)
                    o2_rows.append({"family": fam, "idx": i, "n": n, "delta_6": d6,
                                    "delta_true": delta_true, "abs_err": abs(d6 - delta_true)})
                rows.append(row); by_fam[f"{fam}_n{n}"].append(row)

    comb = summarize(rows)
    o1_pass, o2_max_err = o1_min_slack >= -1e-9, max(r["abs_err"] for r in o2_rows)
    o2_pass, o3_pass = (len(o2_rows) == 10) and (o2_max_err <= 2e-7), o3_max_viol <= 1e-9
    best_s = min((0, 1, 2), key=lambda s: comb[f"median_ratio_hull_{s}"])
    decision = "FAIL" if not (o1_pass and o2_pass and o3_pass) else (
        "BRANCH-GO" if comb[f"median_ratio_hull_{best_s}"] <= 0.5 else "BRANCH-NO-GO")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0], "torch": torch.__version__}
    out = {
        "git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4), "seeds": {"F2": "7100..7149", "F4": "7200..7249"},
        "max_final_fw_gap": max_fw_gap,
        "oracles": {"O1": o1_pass, "O1_min_slack": o1_min_slack, "O1_first_fail": o1_fail,
                    "O2": o2_pass, "O2_max_err": o2_max_err, "O2_rows": o2_rows,
                    "O3": o3_pass, "O3_max_viol": o3_max_viol, "O3_first_fail": o3_fail},
        "decision": decision, "best_s": best_s,
        "combined": comb, "by_family": {k: summarize(v) for k, v in by_fam.items()}, "per_instance": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done decision={decision} best_s={best_s} med_ratio_hull={[round(comb[f'median_ratio_hull_{s}'], 4) for s in (0, 1, 2)]} "
          f"O1={o1_pass}({o1_min_slack:.2e}) O2={o2_pass}({o2_max_err:.2e}) O3={o3_pass}({o3_max_viol:.2e}) "
          f"max_fw_gap={max_fw_gap:.2e} wall={out['wall_sec']}s cpu={out['cpu_sec']}s")


if __name__ == "__main__":
    main()
