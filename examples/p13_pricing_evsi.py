"""P13 W83 pricing example: EVSI gradient design vs EIG-optimal vs grid mean (§256)."""

from __future__ import annotations

import itertools
import json
import pathlib
import time

import torch

from torchoed.criteria import gaussian_evsi

MU0 = torch.tensor([10.0, -1.2], dtype=torch.float64)
SIG0 = torch.diag(torch.tensor([4.0, 0.25], dtype=torch.float64))
ALPHA2 = torch.zeros(2, dtype=torch.float64)
BETA2 = torch.tensor([[2.0, 6.0], [4.0, 20.0]], dtype=torch.float64)
ALPHA3 = torch.zeros(3, dtype=torch.float64)
BETA3 = torch.tensor([[2.0, 6.0], [3.0, 12.0], [4.0, 20.0]], dtype=torch.float64)


def _design(x: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.ones_like(x), x], dim=-1)


def _eig(X: torch.Tensor) -> torch.Tensor:
    xtx = X.transpose(-2, -1) @ X
    m = torch.eye(2, dtype=torch.float64) + SIG0 @ xtx
    return 0.5 * torch.linalg.slogdet(m).logabsdet


def _optimize_lbfgs(k_cost: float, seeds: int, *, alpha: torch.Tensor, beta: torch.Tensor, tau: float | None = None, samples: int = 0) -> list[tuple[float, list[float]]]:
    out = []
    for s in range(seeds):
        g = torch.Generator().manual_seed(1000 + s)
        u = torch.randn(4, generator=g, dtype=torch.float64).requires_grad_(True)
        opt = torch.optim.LBFGS([u], max_iter=200, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            x = 1.0 + 4.0 * torch.sigmoid(u)
            gen = torch.Generator().manual_seed(777) if samples > 0 else None
            res = gaussian_evsi(_design(x), MU0, SIG0, 1.0, alpha, beta, cost=k_cost * x.sum(), tau=tau, samples=samples, generator=gen)
            loss = -res["net"][0]
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            x = 1.0 + 4.0 * torch.sigmoid(u)
            gen = torch.Generator().manual_seed(777) if samples > 0 else None
            val = float(gaussian_evsi(_design(x), MU0, SIG0, 1.0, alpha, beta, cost=k_cost * x.sum(), tau=tau, samples=samples, generator=gen)["net"][0].item())
            out.append((val, sorted(round(v, 6) for v in x.tolist())))
    return out


def main() -> None:
    t0 = time.perf_counter()
    grid = [round(1.0 + 0.1 * i, 1) for i in range(41)]
    xs = torch.tensor(list(itertools.combinations_with_replacement(grid, 4)), dtype=torch.float64)
    n_grid = xs.shape[0]
    assert n_grid == 135_751

    gross_parts, eig_parts = [], []
    for start in range(0, n_grid, 20_000):
        X = _design(xs[start : start + 20_000])
        gross_parts.append(gaussian_evsi(X, MU0, SIG0, 1.0, ALPHA2, BETA2)["gross"])
        eig_parts.append(_eig(X))
    gross = torch.cat(gross_parts)
    eig = torch.cat(eig_parts)
    xsum = xs.sum(dim=1)

    i_evsi = int(gross.argmax().item())
    i_eig = int(eig.argmax().item())
    d_evsi, d_eig = xs[i_evsi].tolist(), xs[i_eig].tolist()
    evsi_max, eig_at_evsi = float(gross[i_evsi].item()), float(eig[i_evsi].item())
    evsi_at_eig, eig_max = float(gross[i_eig].item()), float(eig[i_eig].item())
    mean_evsi = float(gross.mean().item())

    assert d_evsi == [1.0, 5.0, 5.0, 5.0] and abs(evsi_max - 1.7957822358935815) < 1e-9 and abs(eig_at_evsi - 2.2154083994216567) < 1e-9
    assert d_eig == [1.0, 1.0, 5.0, 5.0] and abs(evsi_at_eig - 1.7715178027992153) < 1e-9 and abs(eig_max - 2.2716473911350024) < 1e-9
    assert abs(mean_evsi - 1.662228906422754) < 1e-9

    cost_rows = {}
    for k in (0.02, 0.05, 0.1):
        net = gross - k * xsum
        idx = int(net.argmax().item())
        cost_rows[str(k)] = {"max_net_design": xs[idx].tolist(), "max_net_evsi": float(net[idx].item()), "eig_design_net_evsi": float(net[i_eig].item())}
    assert cost_rows["0.1"]["max_net_design"] == [1.0, 1.0, 1.0, 4.3]
    assert abs(cost_rows["0.1"]["max_net_evsi"] - 0.9106478397757121) < 1e-9 and abs(cost_rows["0.1"]["eig_design_net_evsi"] - 0.5715178027992152) < 1e-9

    grad_rows = {}
    for k, ref in ((0.0, evsi_max), (0.1, cost_rows["0.1"]["max_net_evsi"])):
        starts = _optimize_lbfgs(k, 20, alpha=ALPHA2, beta=BETA2)
        best_v, best_x = max(starts, key=lambda r: r[0])
        worst_v, worst_x = min(starts, key=lambda r: r[0])
        grad_rows[str(k)] = {"best_value": best_v, "best_design": best_x, "within_1e-4_count": sum(1 for v, _ in starts if best_v - v <= 1e-4), "worst_value": worst_v, "worst_design": worst_x, "diff_to_grid": best_v - ref}

    j3_starts = _optimize_lbfgs(0.0, 5, alpha=ALPHA3, beta=BETA3, tau=0.02, samples=20_000)
    j3_best_smooth, j3_best_x = max(j3_starts, key=lambda r: r[0])
    pair = _design(torch.tensor([j3_best_x, d_eig], dtype=torch.float64))
    mc = gaussian_evsi(pair, MU0, SIG0, 1.0, ALPHA3, BETA3, samples=1_000_000, generator=torch.Generator().manual_seed(20261215))
    det = gaussian_evsi(pair, MU0, SIG0, 1.0, ALPHA3, BETA3)

    result = {
        "grid_count": n_grid,
        "enumeration": {
            "max_evsi": {"design": d_evsi, "gross_evsi": evsi_max, "eig": eig_at_evsi},
            "max_eig": {"design": d_eig, "gross_evsi": evsi_at_eig, "eig": eig_max},
            "grid_mean_gross_evsi": mean_evsi,
        },
        "experiment_cost": cost_rows,
        "gradient_j2": grad_rows,
        "j3_smoothed_and_mc": {
            "best_smoothed_value": j3_best_smooth,
            "best_design": j3_best_x,
            "mc_samples": 1_000_000,
            "evsi_design_mc_gross": float(mc["gross"][0].item()),
            "evsi_design_mc_stderr": float(mc["stderr"][0].item()),
            "eig_design_mc_gross": float(mc["gross"][1].item()),
            "eig_design_mc_stderr": float(mc["stderr"][1].item()),
        },
        "j3_deterministic": {
            "evsi_design_gross": float(det["gross"][0].item()),
            "evsi_design_bias_bound": float(det["bias_bound"][0].item()),
            "eig_design_gross": float(det["gross"][1].item()),
            "eig_design_bias_bound": float(det["bias_bound"][1].item()),
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path = pathlib.Path("reports/p13-pricing/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
