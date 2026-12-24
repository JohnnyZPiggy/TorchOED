"""Margin diagnostic for §323 I vs §302 A safe screening on S1-M1/S1-M2 (#2293)."""
from __future__ import annotations

import json, platform, subprocess, sys, time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.s1.cases import load_case
from torchoed import maximin_design
import torchoed.solvers.interior_point as ip


def _screen_ev_diag(sens, values, local, bounds, lam, L, H):
    """Line-by-line recomputation of _maximin_screen_a_ev with margin diagnostics."""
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
    t0 = kappa / (alpha * alpha)
    t1 = (1.0 + Bv).square() / (r * r)
    t2 = tuh * tuh
    c = torch.minimum(torch.minimum(t0, t1), t2)
    d = torch.maximum(bounds * U, t * h / r)
    stat = ((c / d)[:, None] * sens).amax(0)
    mask = stat < 1.0 - 1e-12
    min_idx = torch.stack((t0, t1, t2), dim=-1).argmin(dim=-1)
    rv = float(r.item())
    gv = float(G.item())
    rec = {
        "n_candidates": int(stat.numel()), "stat_min": float(stat.min().item()),
        "stat_lt_1_0": int((stat < 1.0).sum().item()), "stat_lt_1_5": int((stat < 1.5).sum().item()),
        "stat_lt_2_0": int((stat < 2.0).sum().item()), "stat_lt_5_0": int((stat < 5.0).sum().item()),
        "stat_lt_10_0": int((stat < 10.0).sum().item()),
        "C": float(C.item()), "S": float(S.item()), "T": float(T.item()), "r": rv, "G": gv,
        "scenarios": [
            {"k": k, "lam": float(lam[k].item()), "kappa": float(kappa[k].item()), "r": rv, "G": gv,
             "h": float(h[k].item()), "B": float(Bv[k].item()), "alpha": float(alpha[k].item()),
             "c": float(c[k].item()), "d": float(d[k].item()), "t_kappa_alpha2": float(t0[k].item()),
             "t_1pB2_r2": float(t1[k].item()), "t_tuh2": float(t2[k].item()),
             "min_term_idx": int(min_idx[k].item())}
            for k in range(int(lam.numel()))
        ],
    }
    return mask, rec


def _run_case(name: str, case: str, crit: str) -> dict:
    F = load_case(case)
    K, m, p = int(F.shape[0]), int(F.shape[1]), int(F.shape[2])
    B = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64).expand(K, 2, 2).contiguous().clone() if crit == "I" else None
    calls: list[dict] = []
    if crit == "I":
        orig = ip._maximin_screen_i
        def wrapped(sens, values, local, bounds, lam, M, B_in):
            mask = orig(sens, values, local, bounds, lam, M, B_in)
            evM, evB = torch.linalg.eigvalsh(M), torch.linalg.eigvalsh(B_in)
            mask_re, rec = _screen_ev_diag(sens, values, local, bounds, lam, evM[:, 0] / evB[:, -1], evM[:, -1] / evB[:, 0])
            assert torch.equal(mask_re, mask), f"{name} call {len(calls)} mask mismatch"
            rec["call"] = len(calls)
            calls.append(rec)
            return mask
        ip._maximin_screen_i = wrapped
    else:
        orig = ip._maximin_screen_a
        def wrapped(sens, values, local, bounds, lam, M):
            mask = orig(sens, values, local, bounds, lam, M)
            ev = torch.linalg.eigvalsh(M)
            mask_re, rec = _screen_ev_diag(sens, values, local, bounds, lam, ev[:, 0], ev[:, -1])
            assert torch.equal(mask_re, mask), f"{name} call {len(calls)} mask mismatch"
            rec["call"] = len(calls)
            calls.append(rec)
            return mask
        ip._maximin_screen_a = wrapped
    t0_w, t0_c = time.perf_counter(), time.process_time()
    try:
        sol = maximin_design(F, crit, B=B, method="interior", screen=True)
    finally:
        if crit == "I":
            ip._maximin_screen_i = orig
        else:
            ip._maximin_screen_a = orig
    w_s, c_s = time.perf_counter() - t0_w, time.process_time() - t0_c
    if len(calls) > 6:
        for i, rec in enumerate(calls):
            if i not in (0, len(calls) - 1):
                rec.pop("scenarios", None)
    return {
        "name": name, "case": case, "criterion": crit, "m": m, "K": K, "p": p,
        "wall_s": w_s, "cpu_s": c_s, "reason": sol["reason"],
        "ratio_bound": float(sol["ratio_bound"]),
        "worst_efficiency_lower": float(sol["worst_efficiency_lower"]),
        "iterations": int(sol["iterations"]), "screened": int(sol["screened"]),
        "n_calls": len(calls), "calls": calls,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks/s1/cases.py"), "--check"], cwd=REPO_ROOT, text=True, capture_output=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    cases = [_run_case("S1-M1_I", "S1-M1", "I"), _run_case("S1-M2_I", "S1-M2", "I"), _run_case("S1-M2_A", "S1-M2", "A")]
    payload = {
        "issue": 2293, "git_sha": git_sha,
        "env": {"cpu_model": platform.processor() or "unknown", "python": platform.python_version(),
                "torch": torch.__version__, "num_threads": torch.get_num_threads()},
        "frozen_check_exit": proc.returncode, "frozen_check": (proc.stdout + proc.stderr).strip(),
        "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
        "cases": cases,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    for c in cases:
        print(c["name"], f"wall={c['wall_s']:.2f}s calls={c['n_calls']} screened={c['screened']} stat_mins={[round(x['stat_min'], 4) for x in c['calls']]}")


if __name__ == "__main__":
    main()
