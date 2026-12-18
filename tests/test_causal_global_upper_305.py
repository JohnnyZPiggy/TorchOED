import math
import torch

from torchoed.causal import graph_information_bounds


def _diag_family(lams: list[list[list[float]]]) -> list[list[torch.Tensor]]:
    return [[torch.diag(torch.tensor(v, dtype=torch.float64)) for v in row] for row in lams]


def test_single_menu_exact_oracle_305():
    lams = [[[0.5, 2.0]], [[1.5, 0.8]], [[4.0, 3.0]]]
    prior = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    N = 4
    out = graph_information_bounds(_diag_family(lams), prior, torch.tensor([float(N)], dtype=torch.float64))
    s_ind = sum(
        float(prior[k] * prior[l]) * (1.0 - math.prod(
            math.sqrt(2.0 * math.sqrt(lams[k][0][d] * lams[l][0][d]) / (lams[k][0][d] + lams[l][0][d]))
            for d in range(2)
        ) ** N)
        for k in range(3) for l in range(3)
    )
    H = float(-(prior * prior.log()).sum())
    M = 1.0 / float(prior.min())
    B = 2.0 * (M * math.log(M) - M + 1.0) / ((1.0 + M ** -0.5) * (math.sqrt(M) - 1.0) ** 2)
    expected = min(H, math.log1p(2.0 * M * s_ind), B * s_ind, float(out["upper"]))
    assert abs(float(out["global_upper"]) - expected) <= 1e-12
    assert abs(float(out["global_ratio"]) - float(out["lower"]) / expected) <= 1e-12


def test_never_worse_and_bounds_305():
    gen = torch.Generator().manual_seed(305)
    counts = torch.tensor([2.0, 1.0, 1.0], dtype=torch.float64)
    for idx in range(20):
        K = 3 if idx < 10 else 4
        log_lam = torch.empty((K, 3, 2), dtype=torch.float64).uniform_(-6.0, 6.0, generator=gen)
        covs = [[torch.diag(log_lam[k, t].exp()) for t in range(3)] for k in range(K)]
        priors = [
            torch.full((K,), 1.0 / K, dtype=torch.float64),
            torch.tensor([0.8] + [0.2 / (K - 1)] * (K - 1), dtype=torch.float64),
        ]
        for prior in priors:
            out = graph_information_bounds(covs, prior, counts)
            assert float(out["global_ratio"]) >= float(out["ratio_certificate"]) - 1e-12
            assert float(out["global_upper"]) >= float(out["lower"]) - 1e-12


def test_monte_carlo_oracle_305():
    lams = [[[0.4], [2.5]], [[1.8], [0.6]], [[5.0], [3.0]]]
    covs = _diag_family(lams)
    prior = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    N = 3
    out = graph_information_bounds(covs, prior, torch.tensor([2.0, 1.0], dtype=torch.float64))
    U_star = float(out["global_upper"])

    gen = torch.Generator().manual_seed(2107)
    n_draws = 100_000
    log_pi = prior.log()
    vars_t = torch.tensor([[lams[k][t][0] for t in range(2)] for k in range(3)], dtype=torch.float64)
    for n0 in range(N + 1):
        n1 = N - n0
        alloc = [n0, n1]
        g_idx = torch.multinomial(prior, n_draws, replacement=True, generator=gen)
        log_lik = torch.zeros((n_draws, 3), dtype=torch.float64)
        for t, cnt in enumerate(alloc):
            if cnt == 0:
                continue
            std_g = vars_t[g_idx, t].sqrt()[:, None]
            x = torch.randn((n_draws, cnt), dtype=torch.float64, generator=gen) * std_g
            ss = x.square().sum(dim=1, keepdim=True)
            v_all = vars_t[:, t][None, :]
            log_lik = log_lik - 0.5 * (cnt * v_all.log() + ss / v_all)
        log_joint = log_lik + log_pi[None, :]
        log_p_d = torch.logsumexp(log_joint, dim=1)
        mi_samples = log_lik[torch.arange(n_draws), g_idx] - log_p_d
        mi_hat = float(mi_samples.mean())
        se = float(mi_samples.std(unbiased=True) / math.sqrt(n_draws))
        assert U_star >= mi_hat - 4.0 * se
