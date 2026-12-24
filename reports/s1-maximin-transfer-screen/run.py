"""Gate §325 transfer-bound screening measurement on S1-M1 I and S1-M2 A (#2303)."""
from __future__ import annotations

import importlib.util, json, platform, subprocess, sys, time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.s1.cases import load_case
from torchoed import maximin_design
import torchoed.certificates.robust as rob

spec = importlib.util.spec_from_file_location("screen_margin_run", REPO_ROOT / "reports/s1-maximin-i-screen-margin/run.py")
margin_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(margin_mod)

TS = (0.25, 0.5, 1.0, 2.0)


def _active_set_frame():
    # Walk caller frames to grab F, M, and eval_idx from _maximin_active_set
    # without modifying src/ (only used inside this measurement wrapper).
    f = sys._getframe(2)
    while f is not None and f.f_code.co_name != "_maximin_active_set":
        f = f.f_back
    if f is None:
        raise RuntimeError("_maximin_active_set frame not found")
    return f.f_locals


def _transfer_beta(F: torch.Tensor, M: torch.Tensor, alpha: torch.Tensor, l_pos: torch.Tensor,
                   pos_idx: torch.Tensor, zero_idx: torch.Tensor, chunk: int = 100_000) -> torch.Tensor:
    beta = alpha.clone()
    if zero_idx.numel() == 0 or pos_idx.numel() == 0:
        return beta
    m, p = int(F.shape[1]), int(F.shape[2])
    n0, np_ = int(zero_idx.numel()), int(pos_idx.numel())
    chol_0 = torch.linalg.cholesky(M[zero_idx])
    chol_p = torch.linalg.cholesky(M[pos_idx])
    e_min = torch.full((n0, np_, len(TS)), float("inf"), dtype=F.dtype)
    ab_max = torch.zeros((n0, np_, len(TS)), dtype=F.dtype)
    for c0 in range(0, m, chunk):
        c1 = min(c0 + chunk, m)
        V0 = torch.linalg.solve_triangular(chol_0, F[zero_idx, c0:c1].transpose(-1, -2), upper=False)
        Vp = torch.linalg.solve_triangular(chol_p, F[pos_idx, c0:c1].transpose(-1, -2), upper=False)
        A = V0.square().sum(dim=1)  # (n0, C)
        for j in range(np_):
            Bj_base = Vp[j].square().sum(dim=0)  # (C,)
            Cj_base = (V0 * Vp[j].unsqueeze(0)).sum(dim=1)  # (n0, C)
            for ti, t in enumerate(TS):
                B = t * Bj_base.unsqueeze(0)
                C = (t ** 0.5) * Cj_base
                e = A - B if p == 1 else 0.5 * (A - B - torch.sqrt(((A + B).square() - 4.0 * C.square()).clamp_min(0.0)))
                e_min[:, j, ti] = torch.minimum(e_min[:, j, ti], e.amin(dim=1))
                ab_max[:, j, ti] = torch.maximum(ab_max[:, j, ti], (A + B).amax(dim=1))
    delta = e_min - 1e-12 * ab_max
    t_vec = torch.tensor(TS, dtype=F.dtype).view(1, 1, -1)
    cand = (t_vec * l_pos.view(1, -1, 1) + delta).amax(dim=(1, 2))
    beta[zero_idx] = torch.maximum(beta[zero_idx], cand)
    return beta


def _eval_325(sens, values, local, bounds, lam, L, H, F, M):
    U, t = local, values
    C = (lam * t / U).sum()
    S = ((lam / U)[:, None] * sens).sum(0).max()
    T = (t / (bounds * U)).max()
    r = S / C
    G = (T - C * C / S).clamp_min(0.0)
    kappa = H / L
    h = torch.zeros_like(lam)
    Bv = torch.full_like(lam, float("inf"))
    pos = lam > 0
    if bool(pos.any()):
        z = r * U[pos] * H[pos] * G / lam[pos]
        fin = torch.isfinite(z)
        hp = torch.zeros_like(z)
        zf = z[fin]
        hp[fin] = 2.0 / (2.0 + zf + torch.sqrt(zf * (zf + 4.0)))
        h[pos] = hp
        Bp = torch.full_like(z, float("inf"))
        pos_h = fin & (hp > 0)
        Bp[pos_h] = torch.sqrt(kappa[pos][pos_h]) * (1.0 / hp[pos_h] - 1.0)
        Bv[pos] = Bp
    tuh = T * U * H
    alpha = torch.maximum(1.0 / tuh, r * h)
    pos_idx, zero_idx = pos.nonzero().flatten(), (~pos).nonzero().flatten()
    beta = _transfer_beta(F, M, alpha, (r * h)[pos_idx], pos_idx, zero_idx)
    c = torch.minimum(torch.minimum(kappa / (beta * beta), (1.0 + Bv).square() / (r * r)), tuh * tuh)
    d = torch.maximum(bounds * U, t * h / r)
    removed = (beta > 0) & (t / (beta * bounds * U) < C * C / S)
    retained = ~removed
    stat_325 = ((c[retained] / d[retained])[:, None] * sens[retained]).amax(0)
    stat_kpos = ((c[pos] / d[pos])[:, None] * sens[pos]).amax(0)
    mask_325 = stat_325 < 1.0 - 1e-12
    gains = (beta[zero_idx] * tuh[zero_idx]) if zero_idx.numel() > 0 else torch.empty(0, dtype=F.dtype)
    q = [float(gains.min()), float(gains.median()), float(gains.max())] if gains.numel() > 0 else [None, None, None]
    return mask_325, {
        "n_candidates": int(stat_325.numel()), "n_k0": int(zero_idx.numel()), "n_kpos": int(pos_idx.numel()),
        "n_removed": int(removed.sum().item()), "lib_screened": 0, "s325_screened": int(mask_325.sum().item()),
        "stat_325_min": float(stat_325.min().item()), "stat_kpos_min": float(stat_kpos.min().item()),
        "gain_min": q[0], "gain_median": q[1], "gain_max": q[2],
    }


def _run_case(name: str, case: str, crit: str, tol: float = 1e-6) -> dict:
    F = load_case(case)
    K, m, p = int(F.shape[0]), int(F.shape[1]), int(F.shape[2])
    B = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64).expand(K, 2, 2).contiguous().clone() if crit == "I" else None
    calls: list[dict] = []
    flagged_global: set[int] = set()
    orig = rob._maximin_screen_a_ev

    def wrapped(sens, values, local, bounds, lam, L, H):
        mask_lib = orig(sens, values, local, bounds, lam, L, H)
        floc = _active_set_frame()
        mask_325, rec = _eval_325(sens, values, local, bounds, lam, L, H, floc["F"], floc["M"])
        superset_ok = bool(mask_325[mask_lib].all().item()) if bool(mask_lib.any()) else True
        assert superset_ok, f"{name} call {len(calls)}: §325 mask not superset of library mask"
        rec.update(call=len(calls), lib_screened=int(mask_lib.sum().item()), superset_ok=superset_ok)
        if bool(mask_325.any()):
            eidx = floc["eval_idx"]
            flagged_global.update(int(x) for x in eidx[mask_325].tolist())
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
    bad_w = sum(1 for idx in flagged_global if float(w[idx].item()) > 1e-12)
    return {
        "name": name, "case": case, "criterion": crit, "tol": tol, "m": m, "K": K, "p": p,
        "wall_s": w_s, "cpu_s": c_s, "reason": sol["reason"],
        "ratio_bound": float(sol["ratio_bound"]),
        "ratio_bound_certified": float(sol["ratio_bound_certified"]),
        "iterations": int(sol["iterations"]), "screened": int(sol["screened"]),
        "n_calls": len(calls), "flagged_weight_gt_1e12": bad_w, "calls": calls,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks/s1/cases.py"), "--check"], cwd=REPO_ROOT, text=True, capture_output=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    specs = [("S1-M1_I_1e-6", "S1-M1", "I", 1e-6), ("S1-M2_A_1e-6", "S1-M2", "A", 1e-6),
             ("S1-M1_I_1e-8", "S1-M1", "I", 1e-8), ("S1-M1_I_1e-10", "S1-M1", "I", 1e-10)]
    cases = []
    for name, case, crit, tol in specs:
        res = _run_case(name, case, crit, tol)
        cases.append(res)
        print(name, f"wall={res['wall_s']:.2f}s iters={res['iterations']} calls={res['n_calls']} reason={res['reason']} s325={[c['s325_screened'] for c in res['calls']]} kpos_min={[round(c['stat_kpos_min'], 4) for c in res['calls']]}", flush=True)
    p1 = any(c["s325_screened"] > 0 for r in cases for c in r["calls"])
    p2 = all(c["superset_ok"] for r in cases for c in r["calls"])
    p3 = any(c["stat_kpos_min"] < 1.0 for c in cases[-1]["calls"])
    payload = {
        "issue": 2303, "git_sha": git_sha,
        "env": {"cpu_model": platform.processor() or "unknown", "python": platform.python_version(),
                "torch": torch.__version__, "num_threads": torch.get_num_threads()},
        "frozen_check_exit": proc.returncode, "frozen_check": (proc.stdout + proc.stderr).strip(),
        "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
        "predictions": {"P1_any_s325_gt_0": p1, "P2_superset_all_calls": p2, "P3_kpos_lt_1_at_1e-10": p3},
        "cases": cases,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDICTIONS:", payload["predictions"], f"total_wall={payload['total_wall_s']:.2f}s total_cpu={payload['total_cpu_s']:.2f}s")


if __name__ == "__main__":
    main()
