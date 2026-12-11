"""End-to-end A/B-test platform workflow: plan -> randomize -> CUPED -> group-sequential -> always-valid (P10)."""
from __future__ import annotations

import torch

from torchoed.always_valid import always_valid_bernoulli
from torchoed.cuped import ancova_power, cuped_estimate
from torchoed.group_sequential import group_sequential_futility
from torchoed.power import power_means
from torchoed.randomization import stratified_randomization


def _two_sample_diff_se(y: torch.Tensor, t: torch.Tensor) -> tuple[float, float]:
    y1, y0 = y[t == 1.0], y[t == 0.0]
    n1, n0 = y1.numel(), y0.numel()
    diff = float((y1.mean() - y0.mean()).item())
    s_p2 = float(((y1 - y1.mean()).square().sum() + (y0 - y0.mean()).square().sum()).item()) / (n1 + n0 - 2)
    return diff, (s_p2 * (1.0 / n1 + 1.0 / n0)) ** 0.5


def main(seed: int = 0) -> dict[str, object]:
    """Run the P10 A/B-test platform workflow on CPU float64 and return summary metrics."""
    gen = torch.Generator().manual_seed(seed)

    # 1. Plan: unadjusted vs CUPED sample size per arm
    n_unadjusted = int(power_means(0.2, power=0.8)["n"])
    n_cuped = int(ancova_power(0.2, k=1, r2=0.5, power=0.8)["n"])

    # 2. Randomize: N = 2 * n_cuped units across 3 strata
    N = 2 * n_cuped
    s0, s1 = N // 3, N // 3
    s2 = N - s0 - s1
    strata = torch.cat((torch.zeros(s0, dtype=torch.long), torch.ones(s1, dtype=torch.long), torch.full((s2,), 2, dtype=torch.long)))
    block_sizes = (4, 6)
    rand = stratified_randomization(strata, block_sizes=block_sizes, generator=gen)
    assignment = rand["assignment"]

    # 3. Simulate + analyse: CUPED vs unadjusted difference in means
    T = assignment.to(torch.float64)
    x = torch.randn(N, generator=gen, dtype=torch.float64)
    eps = torch.randn(N, generator=gen, dtype=torch.float64)
    y = 0.2 * T + (0.5**0.5) * x + (0.5**0.5) * eps
    cuped = cuped_estimate(y, T, x[:, None])
    unadj_effect, unadj_se = _two_sample_diff_se(y, T)

    # 4. Group-sequential monitoring (3 looks, non-binding futility defaults)
    gs = group_sequential_futility(torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float64))
    look_ns = (N // 3, (2 * N) // 3, N)
    z_looks = []
    for m in look_ns:
        d_m, se_m = _two_sample_diff_se(y[:m], T[:m])
        z_looks.append(d_m / se_m)
    c_bounds, f_bounds = gs["efficacy"].tolist(), gs["futility"].tolist()
    stop_look = 3
    for idx, (zk, ck, fk) in enumerate(zip(z_looks, c_bounds, f_bounds), start=1):
        if zk >= ck or zk < fk:
            stop_look = idx
            break

    # 5. Always-valid binary metric (5000 pairs, p_T = 0.12, p_C = 0.10)
    tr_bin = (torch.rand(5000, generator=gen, dtype=torch.float64) < 0.12).to(torch.float64)
    ct_bin = (torch.rand(5000, generator=gen, dtype=torch.float64) < 0.10).to(torch.float64)
    av = always_valid_bernoulli(tr_bin, ct_bin)
    av_stop = int(av["stop"])
    av_idx = av_stop if av_stop >= 0 else 5000
    av_D = int(av["discordant"][av_idx].item())
    av_x = int(av["positive"][av_idx].item())

    return {
        "n_unadjusted": n_unadjusted, "n_cuped": n_cuped,
        "strata": strata, "assignment": assignment, "max_block_size": max(block_sizes),
        "y": y, "treatment": T,
        "unadjusted_effect": unadj_effect, "unadjusted_se": unadj_se,
        "cuped_effect": float(cuped["effect"]), "cuped_se": float(cuped["se"]),
        "efficacy_bounds": c_bounds, "futility_bounds": f_bounds,
        "z_looks": z_looks, "stop_look": stop_look,
        "av_reject": bool(av["reject"]), "av_stop": av_stop, "av_D": av_D, "av_x": av_x,
        "av_discordant": av["discordant"], "av_positive": av["positive"],
    }


if __name__ == "__main__":
    s = main()
    print(f"Plan: n_unadjusted={s['n_unadjusted']}, n_cuped={s['n_cuped']}")
    print(f"Unadjusted: effect={s['unadjusted_effect']:.4f} (SE={s['unadjusted_se']:.4f})")
    print(f"CUPED:      effect={s['cuped_effect']:.4f} (SE={s['cuped_se']:.4f}) [adjusts for chance covariate imbalance]")
    print(f"Group-seq:  z={[round(v, 3) for v in s['z_looks']]}, stop_look={s['stop_look']}")
    print(f"Always-valid: reject={s['av_reject']}, stop={s['av_stop']}, D={s['av_D']}, x={s['av_x']}")
