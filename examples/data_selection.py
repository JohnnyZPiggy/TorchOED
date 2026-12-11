"""ML data selection on clustered embeddings: D/V-optimal, k-DPP, random, k-center (P10)."""
from __future__ import annotations

import time
import torch

from torchoed.selection import dpp_batch, select_subset

N_POOL, N_TEST, DIM, K_SELECT, RIDGE, N_RANDOM = 2000, 1000, 64, 40, 1.0, 20
_CLUSTER_WEIGHTS = (1, 2, 3, 5, 8, 12, 20, 49)


def make_problem(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate unequal-size Gaussian clusters in R^64 and a noisy linear target."""
    gen = torch.Generator().manual_seed(seed)
    centers = 2.0 * torch.randn((len(_CLUSTER_WEIGHTS), DIM), generator=gen, dtype=torch.float64)

    def _sample(total: int) -> torch.Tensor:
        counts = [total * w // sum(_CLUSTER_WEIGHTS) for w in _CLUSTER_WEIGHTS]
        parts = [centers[c] + 0.5 * torch.randn((n_c, DIM), generator=gen, dtype=torch.float64) for c, n_c in enumerate(counts)]
        x = torch.cat(parts, dim=0)
        return x[torch.randperm(total, generator=gen)]

    x_pool, x_test = _sample(N_POOL), _sample(N_TEST)
    beta = torch.randn((DIM,), generator=gen, dtype=torch.float64) / (DIM ** 0.5)
    y_pool = x_pool @ beta + 0.1 * torch.randn((N_POOL,), generator=gen, dtype=torch.float64)
    y_test = x_test @ beta + 0.1 * torch.randn((N_TEST,), generator=gen, dtype=torch.float64)
    return x_pool, y_pool, x_test, y_test


def _k_center(x: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    first = int(torch.randint(x.shape[0], (1,), generator=gen).item())
    chosen = [first]
    min_sq = (x - x[first]).square().sum(dim=1)
    for _ in range(k - 1):
        min_sq[chosen[-1]] = -1.0
        nxt = int(min_sq.argmax().item())
        chosen.append(nxt)
        min_sq = torch.minimum(min_sq, (x - x[nxt]).square().sum(dim=1))
    return torch.tensor(chosen, dtype=torch.int64)


def _eval_subset(
    x: torch.Tensor, y: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor, idx: torch.Tensor
) -> tuple[float, float]:
    xs, ys = x[idx], y[idx]
    eye = torch.eye(x.shape[1], dtype=torch.float64)
    gram = xs.T @ xs
    psi_d = float(torch.linalg.slogdet(eye + gram / RIDGE).logabsdet.item())
    w_hat = torch.linalg.solve(RIDGE * eye + gram, xs.T @ ys)
    mse = float((x_test @ w_hat - y_test).square().mean().item())
    return psi_d, mse


def main(seed: int = 0) -> dict[str, object]:
    """Compare D/V-optimal subset selection, k-DPP, uniform random, and greedy k-center."""
    t0 = time.perf_counter()
    x, y, x_test, y_test = make_problem(seed)
    gen = torch.Generator().manual_seed(seed + 1)

    b_mat = (x_test.T @ x_test) / float(N_TEST)
    b_mat = 0.5 * (b_mat + b_mat.T)
    d_res = select_subset(x, K_SELECT, ridge=RIDGE)
    v_res = select_subset(x, K_SELECT, ridge=RIDGE, criterion="V", B=b_mat)
    map_res = dpp_batch(x, K_SELECT, mode="map")
    smp_res = dpp_batch(x, K_SELECT, mode="sample", generator=gen)
    kc_idx = _k_center(x, K_SELECT, gen)

    named = [
        ("select_subset_D", d_res["subset"]),
        ("select_subset_V", v_res["subset"]),
        ("dpp_map", map_res["indices"]),
        ("dpp_sample", smp_res["indices"]),
        ("k_center", kc_idx),
    ]
    methods: dict[str, dict[str, object]] = {}
    for name, idx in named:
        psi_d, mse = _eval_subset(x, y, x_test, y_test, idx)
        methods[name] = {"indices": idx.tolist(), "psi_d": psi_d, "test_mse": mse}

    rand_draws = [torch.randperm(N_POOL, generator=gen)[:K_SELECT] for _ in range(N_RANDOM)]
    rand_eval = [_eval_subset(x, y, x_test, y_test, idx) for idx in rand_draws]
    methods["random_median"] = {
        "draws": [idx.tolist() for idx in rand_draws],
        "psi_d": float(torch.tensor([p for p, _ in rand_eval], dtype=torch.float64).median().item()),
        "test_mse": float(torch.tensor([m for _, m in rand_eval], dtype=torch.float64).median().item()),
    }

    return {
        "seed": seed,
        "N": N_POOL,
        "d": DIM,
        "k": K_SELECT,
        "ridge": RIDGE,
        "methods": methods,
        "dpp_map_log_det": float(map_res["log_det"]),
        "dpp_map_log_upper": float(map_res["log_upper"]),
        "runtime_s": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    res = main()
    print(f"{'method':<18} {'Psi_D':>10} {'test_MSE':>10}")
    for name, info in res["methods"].items():
        print(f"{name:<18} {info['psi_d']:10.4f} {info['test_mse']:10.6f}")
    print(f"dpp_map certificate: log_det={res['dpp_map_log_det']:.4f} <= log_upper={res['dpp_map_log_upper']:.4f} ({res['runtime_s']:.2f}s)")
