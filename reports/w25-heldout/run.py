"""Week 25 frozen held-out H69-H70, run once as-is (#2001)."""
from __future__ import annotations

import json, math, platform, subprocess, time
from pathlib import Path
import torch
from torchoed.causal import effect_posterior, nig_node_posterior
from torchoed.quantum import apply_channel, measurement_allocation, pauli_settings, pauli_state, povm_fisher

ROOT, DT, CDT = Path(__file__).resolve().parent, torch.float64, torch.complex128


def main() -> None:
    torch.set_num_threads(1)
    t_all = time.perf_counter()

    # H69: P16 unknown noise variances, chain 1 -> 2 -> 3
    t0 = time.perf_counter()
    phi2 = torch.tensor([[1.0], [-1.0], [2.0], [0.0], [1.0], [-2.0]], dtype=DT)
    y2 = torch.tensor([2.0, 0.0, 3.0, -1.0, 1.0, -3.0], dtype=DT)
    phi3 = torch.tensor([[2.0], [0.0], [3.0], [-1.0], [1.0], [-3.0], [1.0], [2.0]], dtype=DT)
    y3 = torch.tensor([1.0, 1.0, 2.0, 0.0, -1.0, -2.0, 0.0, 3.0], dtype=DT)
    n2 = nig_node_posterior(phi2, y2, a=4.0, b=3.0, tau=2.0)
    n3 = nig_node_posterior(phi3, y3, a=4.0, b=3.0, tau=2.0)
    parents = torch.zeros((3, 3), dtype=torch.bool)
    parents[1, 0] = parents[2, 1] = True
    eff = effect_posterior(
        [torch.zeros(0, dtype=DT), n2["mean"], n3["mean"]],
        [torch.zeros((0, 0), dtype=DT), n2["covariance"], n3["covariance"]],
        parents, 0, 2,
    )
    s69 = time.perf_counter() - t0
    e_ref, v_ref = 304.0 / 351.0, 240664.0 / 2587221.0
    m69 = max(abs(eff["mean"] - e_ref) / abs(e_ref), abs(eff["variance"] - v_ref) / abs(v_ref))
    row69 = {
        "case": "H69", "api": "nig_node_posterior + effect_posterior",
        "mean": eff["mean"], "mean_ref": e_ref, "variance": eff["variance"], "variance_ref": v_ref,
        "node2": {"H": float(n2["precision"].item()), "m": float(n2["mean"].item()),
                  "A": float(n2["shape"]), "B": float(n2["scale"]), "V": float(n2["covariance"].item())},
        "node3": {"H": float(n3["precision"].item()), "m": float(n3["mean"].item()),
                  "A": float(n3["shape"]), "B": float(n3["scale"]), "V": float(n3["covariance"].item())},
        "metric": m69, "threshold": "<= 1e-12", "verdict": "MATCH" if m69 <= 1e-12 else "NO_MATCH",
        "seconds": round(s69, 4),
    }

    # H70: P17 A-optimal Pauli allocation through a depolarizing channel (p = 0.2)
    t0 = time.perf_counter()
    theta = torch.tensor([0.3, 0.0, 0.4], dtype=DT)
    rho, drho = pauli_state(theta)
    p = 0.2
    paulis = torch.tensor([
        [[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]],
    ], dtype=CDT)
    kraus = paulis * torch.tensor([math.sqrt(1.0 - 0.75 * p)] + [math.sqrt(0.25 * p)] * 3, dtype=DT)[:, None, None]
    rho_ch, drho_ch = apply_channel(rho, drho, kraus)
    _, fishers = povm_fisher(rho_ch, drho_ch, pauli_settings(1))
    r70 = measurement_allocation(fishers, "A")
    s70 = time.perf_counter() - t0
    w70 = r70["weights"]
    M70 = (w70[:, None, None] * fishers).sum(dim=0)
    tr_inv = float(torch.trace(torch.linalg.inv(M70)).item())
    a_star = (sum(math.sqrt(1.0 - (0.8 * t) ** 2) for t in (0.3, 0.0, 0.4)) ** 2) / (0.8 ** 2)
    m70 = a_star / tr_inv
    row70 = {
        "case": "H70", "api": 'measurement_allocation(fishers, "A")',
        "weights": [float(x) for x in w70], "tr_inv": tr_inv, "a_star": a_star,
        "metric": m70, "threshold": ">= 1 - 1e-6", "verdict": "MATCH" if m70 >= 1.0 - 1e-6 else "NO_MATCH",
        "certificate": float(r70["efficiency_bound"]), "iterations": int(r70["iterations"]),
        "converged": bool(r70["converged"]), "weight_sum": float(w70.sum()),
        "min_weight": float(w70.min()), "seconds": round(s70, 4),
    }

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {"library_sha": sha, "cpu": platform.processor(), "python": platform.python_version(),
            "torch": torch.__version__, "threads": 1, "wall_seconds": round(time.perf_counter() - t_all, 4)}
    out = {"meta": meta, "rows": [row69, row70]}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
