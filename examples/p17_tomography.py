"""Simulated single-qubit and two-qubit quantum tomography under §269 (#1853)."""

from __future__ import annotations

import json, math, os, platform, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from torchoed.quantum import measurement_allocation, pauli_settings, pauli_state, povm_fisher, sld_fisher

OUT_DIR = ROOT / "reports" / "p17-tomography"
REPS = 2000


def _largest_remainder(w: torch.Tensor, total: int) -> torch.Tensor:
    exact = w * float(total)
    fl = torch.floor(exact).to(torch.int64)
    rem, frac = total - fl.sum(dim=-1), exact - fl.to(exact.dtype)
    if w.ndim == 1:
        fl[torch.argsort(frac, descending=True)[: int(rem.item())]] += 1
        return fl
    order = torch.argsort(frac, dim=-1, descending=True)
    add = (torch.arange(w.shape[-1], device=w.device).unsqueeze(0) < rem.unsqueeze(1)).to(torch.int64)
    return fl.scatter_add(1, order, add)


def _check_state(rho: torch.Tensor) -> None:
    assert abs(rho.trace().real.item() - 1.0) < 1e-12 and abs(rho.trace().imag.item()) < 1e-12
    assert torch.linalg.eigvalsh(rho).min().item() >= -1e-12


def _run_single_qubit() -> list[dict]:
    effects = pauli_settings(1)
    states = {"r_a": torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64),
              "r_b": torch.tensor([0.0, 0.0, 0.95], dtype=torch.float64)}
    w_u = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
    rows = []
    for s_idx, (name, r) in enumerate(states.items()):
        for e_idx, eta in enumerate((0.0, 0.1)):
            rho0, drho0 = pauli_state(r, 1)
            rho = (1.0 - eta) * rho0 + 0.5 * eta * torch.eye(2, dtype=torch.complex128)
            drho = (1.0 - eta) * drho0
            _check_state(rho)
            probs, fishers = povm_fisher(rho, drho, effects)
            tr_j_inv = float(torch.trace(torch.linalg.inv(sld_fisher(rho, drho))).item())
            tr_f_u = float(torch.trace(torch.linalg.inv(torch.einsum("s,sab->ab", w_u, fishers))).item())
            a_res = measurement_allocation(fishers, criterion="A")
            w_a, tr_f_a = a_res["weights"], float(a_res["value"])
            if eta == 0.0:
                c = 1.0 - r.square()
                assert abs(tr_f_u - float((3.0 * c.sum()).item())) < 1e-9
                assert abs(tr_f_a - float((c.sqrt().sum().square()).item())) < 1e-9
            p_plus = probs[:, 0].unsqueeze(0)
            for n_idx, N in enumerate((300, 3000, 30000)):
                for p_idx, policy in enumerate(("uniform", "oracle_A", "two_stage")):
                    torch.manual_seed(1853000 + s_idx * 100 + e_idx * 30 + n_idx * 10 + p_idx)
                    if policy != "two_stage":
                        shots = _largest_remainder(w_u if policy == "uniform" else w_a, N).unsqueeze(0).expand(REPS, 3)
                        k_plus = torch.binomial(shots.to(torch.float64), p_plus.expand(REPS, 3))
                        tr_pred = tr_f_u if policy == "uniform" else tr_f_a
                    else:
                        n1 = N // 10
                        s1 = _largest_remainder(w_u, n1).unsqueeze(0).expand(REPS, 3)
                        k1 = torch.binomial(s1.to(torch.float64), p_plus.expand(REPS, 3))
                        r1 = (2.0 * k1 / s1.to(torch.float64) - 1.0) / (1.0 - eta)
                        norms = r1.norm(dim=1, keepdim=True).clamp_min(1e-12)
                        r1 = torch.where(norms > 0.99, r1 * (0.99 / norms), r1)
                        w2 = (1.0 - ((1.0 - eta) * r1).square()).clamp_min(1e-12).sqrt()
                        s2 = _largest_remainder(w2 / w2.sum(dim=1, keepdim=True), N - n1)
                        shots, k_plus = s1 + s2, k1 + torch.binomial(s2.to(torch.float64), p_plus.expand(REPS, 3))
                        tr_pred = tr_f_a
                    r_hat = (2.0 * k_plus / shots.to(torch.float64) - 1.0) / (1.0 - eta)
                    r_norm = r_hat.norm(dim=1, keepdim=True)
                    r_proj = torch.where(r_norm > 1.0, r_hat / r_norm, r_hat)
                    err_raw = N * (r_hat - r).square().sum(dim=1)
                    err_proj = N * (r_proj - r).square().sum(dim=1)
                    rows.append({
                        "state": name, "eta": eta, "N": N, "policy": policy,
                        "raw_mse_N": float(err_raw.mean().item()), "raw_se": float(err_raw.std(unbiased=True).item() / math.sqrt(REPS)),
                        "proj_mse_N": float(err_proj.mean().item()), "proj_se": float(err_proj.std(unbiased=True).item() / math.sqrt(REPS)),
                        "fisher_tr_inv": tr_pred, "sld_tr_inv": tr_j_inv,
                        "frac_unphysical": float((r_norm.squeeze(1) > 1.0).to(torch.float64).mean().item()),
                    })
    return rows


def _run_two_qubits() -> dict:
    theta = torch.zeros(15, dtype=torch.float64)
    theta[4], theta[9], theta[14] = 0.8, -0.8, 0.8
    rho, drho = pauli_state(theta, 2)
    _check_state(rho)
    effects = pauli_settings(2)
    probs, fishers = povm_fisher(rho, drho, effects)
    tr_j_inv = float(torch.trace(torch.linalg.inv(sld_fisher(rho, drho))).item())
    w_u = torch.full((9,), 1.0 / 9.0, dtype=torch.float64)
    tr_u = float(torch.trace(torch.linalg.inv(torch.einsum("s,sab->ab", w_u, fishers))).item())
    d_res, a_res = measurement_allocation(fishers, criterion="D"), measurement_allocation(fishers, criterion="A")
    tr_d, tr_a = float(torch.trace(torch.linalg.inv(d_res["information"])).item()), float(a_res["value"])

    g_const = torch.einsum("pij,soji->sop", drho, effects).real
    signs = 4.0 * g_const
    meas_mask = (signs.abs() > 0.5).any(dim=1).to(torch.float64)
    N, sim, eye4 = 9000, {}, torch.eye(4, dtype=torch.complex128)
    for idx, (pol, w, tr_pred) in enumerate((("uniform", w_u, tr_u), ("A_optimal", a_res["weights"], tr_a))):
        torch.manual_seed(1853200 + idx)
        shots = _largest_remainder(w, N)
        counts = torch.zeros((REPS, 9, 4), dtype=torch.float64)
        for s in range(9):
            n_s = int(shots[s].item())
            if n_s > 0:
                draws = torch.multinomial(probs[s].expand(REPS, 4), n_s, replacement=True)
                counts[:, s].scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float64))
        th_lin = torch.einsum("rso,sop->rp", counts, signs) / torch.einsum("s,sp->p", shots.to(torch.float64), meas_mask).unsqueeze(0)
        th_fs, fallbacks = th_lin.clone(), 0
        for r_i in range(REPS):
            rho_h = 0.25 * eye4 + torch.einsum("p,pij->ij", th_lin[r_i].to(torch.complex128), drho)
            if torch.linalg.eigvalsh(rho_h).min().item() < -1e-12:
                fallbacks += 1
                continue
            p_h = torch.einsum("ij,soji->so", rho_h, effects).real
            if p_h.min().item() <= 1e-6:
                fallbacks += 1
                continue
            score = torch.einsum("so,sop->p", counts[r_i] / p_h, g_const)
            F_tot = torch.einsum("s,sop,soq,so->pq", shots.to(torch.float64), g_const, g_const, 1.0 / p_h)
            th_fs[r_i] = th_lin[r_i] + torch.linalg.solve(F_tot, score)
        e_lin, e_fs = N * (th_lin - theta).square().sum(dim=1), N * (th_fs - theta).square().sum(dim=1)
        sim[pol] = {
            "shots": shots.tolist(), "fisher_tr_inv": tr_pred,
            "lin_mse_N": float(e_lin.mean().item()), "lin_se": float(e_lin.std(unbiased=True).item() / math.sqrt(REPS)),
            "fs_mse_N": float(e_fs.mean().item()), "fs_se": float(e_fs.std(unbiased=True).item() / math.sqrt(REPS)),
            "fallback_count": fallbacks,
        }
    return {
        "N": N, "tr_j_inv": tr_j_inv, "tr_m_inv": {"uniform": tr_u, "D": tr_d, "A": tr_a},
        "D_weights": d_res["weights"].tolist(), "D_efficiency": float(d_res["efficiency_bound"]),
        "A_weights": a_res["weights"].tolist(), "A_efficiency": float(a_res["efficiency_bound"]),
        "simulation": sim,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    q1, q2 = _run_single_qubit(), _run_two_qubits()
    wall = time.perf_counter() - t0
    out = {
        "reps": REPS, "wall_seconds": wall,
        "environment": {"cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()), "os": platform.platform(),
                        "python": platform.python_version(), "torch": torch.__version__},
        "single_qubit": q1, "two_qubit": q2,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {wall:.2f}s -> {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
