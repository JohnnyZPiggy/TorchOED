"""Gate §327 centred-numerator & direct-ratio screening measurement on S1 (#2316)."""
from __future__ import annotations

import importlib.util, json, os, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.s1.cases import load_case
from torchoed import maximin_design
import torchoed.certificates.robust as rob

_spec = importlib.util.spec_from_file_location("s325_run", REPO_ROOT / "reports/s1-maximin-transfer-screen/run.py")
_s325 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s325)


def _cpu_model() -> str:
    if sys.platform == "win32":
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True, capture_output=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0].strip()
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")


def _compute_ell(F: torch.Tensor, M: torch.Tensor, eval_idx: torch.Tensor, pos: torch.Tensor, chunk: int = 100_000) -> torch.Tensor:
    pos_idx = pos.nonzero().flatten()
    n_pos, n_eval = int(pos_idx.numel()), int(eval_idx.numel())
    ell = torch.empty((n_pos, n_eval), dtype=F.dtype, device=F.device)
    if n_pos == 0 or n_eval == 0:
        return ell
    chols = torch.linalg.cholesky(M[pos_idx])
    for c0 in range(0, n_eval, chunk):
        c1 = min(c0 + chunk, n_eval)
        idx = eval_idx[c0:c1]
        V = torch.linalg.solve_triangular(chols, F[pos_idx][:, idx].transpose(-1, -2), upper=False)
        ell[:, c0:c1] = V.square().sum(dim=1)
    return ell


def _eval_rules(sens, values, local, bounds, lam, L, H, F, M, eval_idx):
    U, t = local, values
    C = (lam * t / U).sum()
    S = ((lam / U)[:, None] * sens).sum(0).max()
    T = (t / (bounds * U)).max()
    r = S / C
    G = (T - C * C / S).clamp_min(0.0)
    eps = float((G / T).item()) if float(T.item()) > 0 else float("inf")
    kappa = H / L
    sk_all = torch.sqrt(kappa)
    h = torch.zeros_like(lam)
    B = torch.full_like(lam, float("inf"))
    u_all = torch.ones_like(lam)
    e_all = torch.full_like(lam, float("inf"))
    c_cent = torch.full_like(lam, float("inf"))
    pos = lam > 0
    if bool(pos.any()):
        z = r * U[pos] * H[pos] * G / lam[pos]
        fin = torch.isfinite(z)
        zf = z[fin]
        hp = torch.zeros_like(z)
        hp[fin] = 2.0 / (2.0 + zf + torch.sqrt(zf * (zf + 4.0)))
        h[pos] = hp
        sk = sk_all[pos]
        Bp = torch.full_like(z, float("inf"))
        pos_h = fin & (hp > 0)
        Bp[pos_h] = sk[pos_h] * (1.0 / hp[pos_h] - 1.0)
        B[pos] = Bp
        ef = 0.5 * torch.sqrt(zf) * torch.sqrt(zf + 4.0)
        uf = 1.0 + 0.5 * zf
        ep, up = torch.full_like(z, float("inf")), torch.ones_like(z)
        ep[fin], up[fin] = ef, uf
        e_all[pos], u_all[pos] = ep, up
        cp = torch.full_like(z, float("inf"))
        cp[fin] = ((uf + sk[fin] * ef) / r).square()
        c_cent[pos] = cp
    tuh = T * U * H
    alpha = torch.maximum(1.0 / tuh, r * h)
    c_old = torch.minimum(torch.minimum(kappa / (alpha * alpha), (1.0 + B).square() / (r * r)), tuh * tuh)
    c_a = torch.minimum(c_old, c_cent)
    d = torch.maximum(bounds * U, t * h / r)
    stat_old = ((c_old / d)[:, None] * sens).amax(0)
    stat_a = ((c_a / d)[:, None] * sens).amax(0)
    mask_old = stat_old < 1.0 - 1e-12
    mask_a = stat_a < 1.0 - 1e-12
    stat_old_kpos = ((c_old[pos] / d[pos])[:, None] * sens[pos]).amax(0)
    stat_a_kpos = ((c_a[pos] / d[pos])[:, None] * sens[pos]).amax(0)
    # §327 (b) direct ratio bounds on K_+ with h_k > 0
    ab_terms = (c_a / d)[:, None] * sens
    ab_kpos_terms = ab_terms[pos].clone()
    pos_idx = pos.nonzero().flatten()
    if pos_idx.numel() > 0:
        ell = _compute_ell(F, M, eval_idx, pos)
        hp = h[pos]
        act = torch.isfinite(e_all[pos]) & (hp > 0)
        if bool(act.any()):
            uk = u_all[pos][act, None]
            ek = e_all[pos][act, None]
            xk = uk + ek
            hk = hp[act, None]
            tk = t[pos][act, None]
            Lk = L[pos][act, None]
            ak = sens[pos][act]
            lk = ell[act]
            rho1 = (uk * torch.sqrt(ak.clamp_min(0.0)) + ek * torch.sqrt((lk / Lk).clamp_min(0.0))).square() / (r * hk * tk)
            rho2 = xk * lk / r
            rho = torch.minimum(rho1, rho2)
            ab_kpos_terms[act] = torch.minimum(ab_kpos_terms[act], rho)
    ab_terms[pos] = ab_kpos_terms
    stat_ab = ab_terms.amax(0)
    stat_ab_kpos = ab_kpos_terms.amax(0)
    mask_ab = stat_ab < 1.0 - 1e-12
    # §327 (c) gap threshold
    q = sens[pos] / t[pos, None]
    valid = q.amax(0) < 1.0
    n_valid = int(valid.sum().item())
    g0_over_t_min = None
    if n_valid > 0:
        qv = q[:, valid]
        g0_mat = torch.full_like(qv, float("inf"))
        qp = qv > 0
        if bool(qp.any()):
            sv = sk_all[pos, None].expand_as(qv)[qp]
            rv = (r / qv[qp]).pow(1.0 / (1.0 + 2.0 * sv))
            lv = lam[pos, None].expand_as(qv)[qp]
            Uv = U[pos, None].expand_as(qv)[qp]
            Hv = H[pos, None].expand_as(qv)[qp]
            g0_mat[qp] = lv * (rv - 1.0).square() / (r * Uv * Hv * rv)
        g0_over_t_min = float((g0_mat.amin(0) / T).min().item())
    return mask_old, mask_a, mask_ab, {
        "n_candidates": int(sens.shape[1]), "n_kpos": int(pos_idx.numel()),
        "eps_G_over_T": eps, "min_G0_over_T": g0_over_t_min, "n_max_q_lt_1": n_valid,
        "threshold_reached": bool(g0_over_t_min is not None and eps < g0_over_t_min),
        "screened_302": int(mask_old.sum().item()), "screened_327a": int(mask_a.sum().item()),
        "screened_327ab": int(mask_ab.sum().item()),
        "kpos_min_302": float(stat_old_kpos.min().item()), "kpos_min_327a": float(stat_a_kpos.min().item()),
        "kpos_min_327ab": float(stat_ab_kpos.min().item()),
    }


def _run_case(name: str, case: str, crit: str, tol: float) -> dict:
    F = load_case(case)
    K, m, p = int(F.shape[0]), int(F.shape[1]), int(F.shape[2])
    B = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64).expand(K, 2, 2).contiguous().clone() if crit == "I" else None
    calls, flagged = [], {"302": set(), "327a": set(), "327ab": set()}
    orig = rob._maximin_screen_a_ev

    def wrapped(sens, values, local, bounds, lam, L, H):
        mask_lib = orig(sens, values, local, bounds, lam, L, H)
        floc = _s325._active_set_frame()
        m_old, m_a, m_ab, rec = _eval_rules(sens, values, local, bounds, lam, L, H, floc["F"], floc["M"], floc["eval_idx"])
        assert torch.equal(mask_lib, m_a), f"{name} call {len(calls)}: library mask mismatch"
        rec["call"] = len(calls)
        eidx = floc["eval_idx"]
        for key, msk in (("302", m_old), ("327a", m_a), ("327ab", m_ab)):
            if bool(msk.any()):
                flagged[key].update(int(x) for x in eidx[msk].tolist())
        calls.append(rec)
        return mask_lib

    rob._maximin_screen_a_ev = wrapped
    t0_w, t0_c = time.perf_counter(), time.process_time()
    try:
        sol = maximin_design(F, crit, B=B, method="interior", screen=True, tol=tol)
    finally:
        rob._maximin_screen_a_ev = orig
    w_s, c_s = time.perf_counter() - t0_w, time.process_time() - t0_c
    w = sol["weights"]
    bad = {k: sum(1 for idx in s if float(w[idx].item()) > 1e-12) for k, s in flagged.items()}
    return {
        "name": name, "case": case, "criterion": crit, "tol": tol, "m": m, "K": K, "p": p,
        "wall_s": w_s, "cpu_s": c_s, "reason": sol["reason"], "ratio_bound_certified": float(sol["ratio_bound_certified"]),
        "iterations": int(sol["iterations"]), "screened": int(sol["screened"]),
        "n_calls": len(calls), "flagged_weight_gt_1e12": bad, "calls": calls,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks/s1/cases.py"), "--check"], cwd=REPO_ROOT, text=True, capture_output=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    specs = [("S1-M1_I_1e-6", "S1-M1", "I", 1e-6), ("S1-M2_A_1e-6", "S1-M2", "A", 1e-6),
             ("S1-M1_I_1e-8", "S1-M1", "I", 1e-8), ("S1-M1_I_1e-10", "S1-M1", "I", 1e-10)]
    cases = [_run_case(*sp) for sp in specs]
    for r in cases:
        print(r["name"], f"wall={r['wall_s']:.2f}s cpu={r['cpu_s']:.2f}s iters={r['iterations']} calls={r['n_calls']} "
              f"327a={[c['screened_327a'] for c in r['calls']]} 327ab={[c['screened_327ab'] for c in r['calls']]}", flush=True)
    p1 = any(c["screened_327a"] >= 1 for r in cases for c in r["calls"])
    p2 = any(c["screened_327ab"] >= 1 for r in cases for c in r["calls"])
    p3 = all(v == 0 for r in cases for v in r["flagged_weight_gt_1e12"].values())
    p4 = any(c["threshold_reached"] for c in cases[-1]["calls"])
    payload = {
        "issue": 2316, "git_sha": git_sha,
        "env": {"cpu_model": _cpu_model(), "python": platform.python_version(),
                "torch": torch.__version__, "num_threads": torch.get_num_threads()},
        "frozen_check_exit": proc.returncode, "frozen_check": (proc.stdout + proc.stderr).strip(),
        "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
        "predictions": {"P1_any_327a_gt_0": p1, "P2_any_327ab_gt_0": p2, "P3_no_flagged_gt_1e12": p3, "P4_threshold_reached_1e-10": p4},
        "cases": cases,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDICTIONS:", payload["predictions"], f"total_wall={payload['total_wall_s']:.2f}s total_cpu={payload['total_cpu_s']:.2f}s")


if __name__ == "__main__":
    main()
