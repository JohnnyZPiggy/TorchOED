"""S1 / RQ3 / P3: Gate §308 joint optimal-mass bound and sharper deletion loss feasibility (#2155)."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.s1.cases import digest, load_case
from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_deletion_gamma, _maximin_weight_bounds
from torchoed.information import weighted_information
import torchoed.solvers.interior_point as ip_mod

ROOT = Path(__file__).resolve().parent
THETAS = (0.5, 0.9, 0.99)


def joint_mass(s: torch.Tensor, H: torch.Tensor, phi: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """§308 (e) joint bound E0(R) on removed optimal mass."""
    if not bool(mask.any()):
        return s.new_zeros(())
    dR = (H - s)[mask].min()
    if float(dR.item()) <= 0.0:
        return s.new_ones(())
    return (phi / dR).clamp(max=1.0)


def deletion_loss(
    eps_R: torch.Tensor, d_R: torch.Tensor, a: torch.Tensor, E0: float | torch.Tensor, p: int, crit: str,
) -> float:
    """§308 (c) sharper certified deletion loss delta'_D or delta'_A."""
    e0 = float(E0.item()) if isinstance(E0, torch.Tensor) else float(E0)
    if eps_R.numel() == 0 or e0 <= 0.0:
        return 0.0
    e = eps_R.clamp(max=1.0)
    c = d_R / a[:, None]
    B = torch.minimum((c * e).sum(-1), e0 * c.amax(-1))
    c1 = (c - 1.0).clamp_min(0.0)
    L = torch.minimum((c1 * e).sum(-1), e0 * c1.amax(-1))
    b = torch.minimum(B, e0 + L)
    if e0 < 1.0:
        gamma = torch.maximum(1.0 - B, 1.0 - L / (1.0 - e0)).clamp(0.0, 1.0)
    else:
        gamma = (1.0 - B).clamp(0.0, 1.0)
    inf = torch.full_like(b, float("inf"))
    if crit == "D":
        cp = (c / p - 1.0).clamp_min(0.0)
        LD = torch.minimum((cp * e).sum(-1), e0 * cp.amax(-1))
        Dk = torch.where(b < 1.0, LD + b.square() / (2.0 * p * (1.0 - b)), inf)
        g_term = torch.where(gamma > 0.0, -gamma.log(), inf)
        return float(torch.minimum(g_term, Dk).max().item())
    Ak = torch.where(b < 1.0, L + b.square() / (1.0 - b), inf)
    g_term = torch.where(gamma > 0.0, 1.0 / gamma - 1.0, inf)
    return float(torch.minimum(g_term, Ak).max().item())


def _check() -> bool:
    """Verify #2143 and #2136 hand checks in exact Fraction and torch float64 to 1e-15."""
    # (i) #2143 hand check: K=2 identical, p=1, f^2=(1, 1/2, 1/2), w=(1/2, 1/4, 1/4) -> M=3/4
    f2 = [Fraction(1), Fraction(1, 2), Fraction(1, 2)]
    M = Fraction(1, 2) * 1 + Fraction(1, 4) * Fraction(1, 2) + Fraction(1, 4) * Fraction(1, 2)
    assert M == Fraction(3, 4)
    # D: d_i = f_i^2 / M = (4/3, 2/3, 2/3), H = 4/3, exp(-g) = 3/4 -> Phi_D = H*(1-3/4) = 1/3, dR = 2/3 -> E0 = 1/2
    s_d_fr = [x / M for x in f2]
    H_d_fr = max(s_d_fr)
    phi_d_fr = H_d_fr * (1 - Fraction(3, 4))
    e0_d_fr = phi_d_fr / min(H_d_fr - s_d_fr[i] for i in (1, 2))
    assert phi_d_fr == Fraction(1, 3) and e0_d_fr == Fraction(1, 2)
    # A: U_k=1, T=4/3, C=1/M=4/3, s_i = f_i^2/M^2 = (16/9, 8/9, 8/9), S=16/9, r=S/C=4/3, G=T-C^2/S=1/3, Phi_A=r^2 G=16/27
    s_a_fr = [x / (M * M) for x in f2]
    H_a_fr = max(s_a_fr)
    C_fr, T_fr = Fraction(1) / M, Fraction(4, 3)
    r_fr = H_a_fr / C_fr
    G_fr = T_fr - (C_fr * C_fr) / H_a_fr
    phi_a_fr = r_fr * r_fr * G_fr
    e0_a_fr = phi_a_fr / min(H_a_fr - s_a_fr[i] for i in (1, 2))
    assert phi_a_fr == Fraction(16, 27) and e0_a_fr == Fraction(2, 3)

    # (ii) #2136 matrix hand check: X=I_2 (p=2), C=diag(1/50, 0), e=t=1/100, c=2
    e_fr, c_fr, p_fr = Fraction(1, 100), Fraction(2), 2
    B_fr = e_fr * c_fr
    L_fr = e_fr * (c_fr - 1)
    g_fr = max(1 - B_fr, 1 - L_fr / (1 - e_fr))
    D_rem_fr = (B_fr * B_fr) / (2 * p_fr * (1 - B_fr))
    assert B_fr == Fraction(1, 50) and L_fr == Fraction(1, 100) and g_fr == Fraction(98, 99) and D_rem_fr == Fraction(1, 9800)

    # (iii) Torch agreement to 1e-15
    mask = torch.tensor([False, True, True])
    e0_d_t = float(joint_mass(torch.tensor([float(x) for x in s_d_fr], dtype=torch.float64),
                              torch.tensor(float(H_d_fr), dtype=torch.float64),
                              torch.tensor(float(phi_d_fr), dtype=torch.float64), mask).item())
    e0_a_t = float(joint_mass(torch.tensor([float(x) for x in s_a_fr], dtype=torch.float64),
                              torch.tensor(float(H_a_fr), dtype=torch.float64),
                              torch.tensor(float(phi_a_fr), dtype=torch.float64), mask).item())
    dl_t = deletion_loss(torch.tensor([float(e_fr)], dtype=torch.float64),
                         torch.tensor([[float(c_fr)]], dtype=torch.float64),
                         torch.tensor([1.0], dtype=torch.float64), float(e_fr), p_fr, "D")
    err = max(abs(e0_d_t - float(e0_d_fr)), abs(e0_a_t - float(e0_a_fr)), abs(dl_t - float(D_rem_fr)))
    ok = err < 1e-15
    print(f"CHECK #2143/#2136 exact+torch: max_err={err:.3e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def _compute_a_d(sens: torch.Tensor, values: torch.Tensor, local: torch.Tensor,
                 bounds: torch.Tensor, lam: torch.Tensor, p: int) -> torch.Tensor:
    """Exact §299 a_k as computed inside _maximin_screen."""
    v_minus = (values - local + p * bounds.log()) / p
    v_plus = (values - local) / p
    L = v_minus.min()
    q = (lam[:, None] * sens).sum(0).max() / p
    g = ((lam * v_plus).sum() + q.log() - L).clamp_min(0.0)
    t = sens.amax(1)
    log_d = p * L + local - values
    log_a = log_d + (p - 1) * torch.log((p - 1) / t) if p > 1 else log_d
    pos = lam > 0
    if bool(pos.any()):
        s = p * g / lam[pos]
        lo, hi = -s - 1.0, torch.zeros_like(s)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            ge = (torch.exp(mid) - 1.0 - mid) >= s
            lo = torch.where(ge, mid, lo)
            hi = torch.where(ge, hi, mid)
        log_a = log_a.clone()
        log_a[pos] = torch.maximum(log_a[pos], q.log() + lo)
    return log_a.exp()


def _measure_case(case_name: str, crit: str) -> dict:
    F = load_case(case_name)
    in_sha = digest(F)
    K, m, p = F.shape
    rounds: list[dict] = []
    orig_eval = ip_mod._maximin_evaluate

    def wrapped_eval(F_in, weights, criterion, B, lam, local, bounds, *, scan="float64"):
        sens, cert = orig_eval(F_in, weights, criterion, B, lam, local, bounds, scan=scan)
        values = cert["scenario_values"]
        rb = float(cert["ratio_bound"])
        eps = _maximin_weight_bounds(criterion, sens, values, local, bounds, lam, rb, p)
        if criterion == "D":
            s = (lam[:, None] * sens).sum(0)
            H = s.max()
            gap = float(max(0.0, -math.log(max(rb, 1e-300))))
            phi = H * (-torch.expm1(torch.tensor(-gap, dtype=F_in.dtype)))
            a = _compute_a_d(sens, values, local, bounds, lam, p)
            H_inv = None
        else:
            U, t = local, values
            C = (lam * t / U).sum()
            s = ((lam / U)[:, None] * sens).sum(0)
            H = s.max()
            T = (t / (bounds * U)).max()
            r = H / C
            G = (T - C * C / H).clamp_min(0.0)
            gap = float(G.item())
            phi = r * r * G
            H_inv, H_eig = [], []
            for j in range(K):
                M = weighted_information(F_in[j], weights, max_elements=max(1_000_000, F_in[j].numel()))
                H_inv.append(torch.cholesky_inverse(torch.linalg.cholesky(M)))
                H_eig.append(torch.linalg.eigvalsh(M)[-1])
            a = 1.0 / (T * U * torch.stack(H_eig))
        off_supp = weights == 0
        per_theta = []
        for th in THETAS:
            mask = off_supp & (s <= th * H)
            r_cnt = int(mask.sum().item())
            if r_cnt == 0:
                per_theta.append({"theta": th, "r_frac": 0.0, "sum_eps": 0.0, "e0": 0.0, "delta_prime": 0.0, "delta_303": 0.0})
                continue
            eps_R = eps[mask]
            sum_eps = float(eps_R.clamp(max=1.0).sum().item())
            e0_r = float(joint_mass(s, H, phi, mask).item())
            e0 = min(e0_r, sum_eps)
            if criterion == "D":
                d_R = sens[:, mask]
            else:
                idx = torch.nonzero(mask, as_tuple=False).flatten()
                d_R = torch.stack([(F_in[j, idx] * (F_in[j, idx] @ H_inv[j])).sum(1) for j in range(K)])
            dp = deletion_loss(eps_R, d_R, a, e0, p, criterion)
            gam = float(_maximin_deletion_gamma(eps_R, d_R, a).item())
            d303 = float("inf") if gam <= 0.0 else (-math.log(gam) if criterion == "D" else (1.0 / gam - 1.0))
            per_theta.append({"theta": th, "r_frac": r_cnt / m, "sum_eps": sum_eps, "e0": e0_r, "delta_prime": dp, "delta_303": d303})
        rounds.append({"round": len(rounds) + 1, "gap": gap, "ratio_bound": rb, "thetas": per_theta})
        return sens, cert

    t0 = time.perf_counter()
    ip_mod._maximin_evaluate = wrapped_eval
    try:
        res = maximin_design(F, crit, method="interior", screen=False)
    finally:
        ip_mod._maximin_evaluate = orig_eval
    wall_s = time.perf_counter() - t0
    pre_rounds = rounds[:-1] if len(rounds) > 1 else []
    worth = any(
        t["delta_prime"] <= 1e-7 and t["r_frac"] >= 0.5
        for r in pre_rounds for t in r["thetas"]
    )
    return {
        "case": case_name, "crit": crit, "input_sha256": in_sha, "wall_s": wall_s,
        "ratio_bound": float(res["ratio_bound"]), "reason": res["reason"],
        "rounds": rounds, "decision": "YES" if worth else "NO",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if _check() else 1)

    assert _check()
    torch.set_num_threads(1)
    t_start = time.perf_counter()
    runs = [_measure_case(c, cr) for c in ("S1-M1", "S1-M2") for cr in ("D", "A")]
    wall_s = time.perf_counter() - t_start
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    out = {
        "issue": 2155, "library_sha": sha,
        "host": {"cpu": platform.processor(), "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__},
        "wall_s": wall_s, "runs": runs,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# S1 / RQ3 / P3: Gate §308 Deletion Feasibility Table (#2155)", "",
        f"- **Host:** {out['host']['cpu']} ({out['host']['os']}); Python {out['host']['python']} / PyTorch {out['host']['torch']} (1 CPU thread)",
        f"- **Library SHA:** `{sha}`",
        f"- **Total wall:** `{wall_s:.3f} s`", "",
        "## Decisions (δ′ ≤ 1e-7 and |R|/m ≥ 0.5 on a round before certification)", "",
    ]
    for r in runs:
        lines.append(f"- **{r['case']} {r['crit']}:** **{r['decision']}** (`ratio_bound={r['ratio_bound']:.12f}`, `reason={r['reason']}`, `wall={r['wall_s']:.2f}s`, `input_sha256={r['input_sha256'][:16]}...`)")
    lines += [
        "", "## Per-round table", "",
        "| Case | Crit | Round | g / G | θ | |R|/m | Σε | E0 | δ′ | δ(§303) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        for rd in r["rounds"]:
            for t in rd["thetas"]:
                dp = f"{t['delta_prime']:.3e}" if math.isfinite(t["delta_prime"]) else "inf"
                d3 = f"{t['delta_303']:.3e}" if math.isfinite(t["delta_303"]) else "inf"
                lines.append(
                    f"| {r['case']} | {r['crit']} | {rd['round']} | {rd['gap']:.3e} | {t['theta']:.2f} "
                    f"| {t['r_frac']:.4f} | {t['sum_eps']:.3e} | {t['e0']:.3e} | {dp} | {d3} |"
                )
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"DONE wall={wall_s:.2f}s decisions={[(r['case'], r['crit'], r['decision']) for r in runs]}")


if __name__ == "__main__":
    main()
