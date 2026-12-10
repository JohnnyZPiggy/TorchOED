"""§201 InfoNCE and NWJ critic EIG lower bound tests."""
import math
import pytest
import torch

from torchoed.bayes import _infonce_batch_terms, infonce_eig_bound, nwj_eig_bound


def test_exact_discrete_oracle_201a():
    p_err = 0.1
    p_cond = [[1.0 - p_err, p_err], [p_err, 1.0 - p_err]]
    eig_exact = math.log(2.0) + p_err * math.log(p_err) + (1.0 - p_err) * math.log(1.0 - p_err)
    # Exact enumeration over (theta1, theta2, J, y)
    infonce_enum = 0.0
    gap_kl = 0.0
    for t1 in (0, 1):
        for t2 in (0, 1):
            mix = [0.5 * (p_cond[t1][y] + p_cond[t2][y]) for y in (0, 1)]
            gap_kl += 0.25 * sum(m * math.log(m / 0.5) for m in mix)
            for j, tj in enumerate((t1, t2)):
                for y in (0, 1):
                    prob = 0.25 * 0.5 * p_cond[tj][y]
                    s = [math.log(p_cond[t1][y]), math.log(p_cond[t2][y])]
                    lse = max(s) + math.log(math.exp(s[0] - max(s)) + math.exp(s[1] - max(s)))
                    infonce_enum += prob * (s[j] - lse + math.log(2.0))
    assert math.isclose(infonce_enum, eig_exact - gap_kl, rel_tol=0.0, abs_tol=1e-14)
    g = torch.Generator().manual_seed(11)
    n = 100_000
    theta = torch.randint(0, 2, (n, 2, 1), generator=g, dtype=torch.float64)
    flip = (torch.rand((n, 2, 1), generator=g, dtype=torch.float64) < p_err).to(torch.float64)
    y = (theta + flip) % 2.0
    log_p = lambda th, yy: torch.where(th == yy, math.log(1.0 - p_err), math.log(p_err)).squeeze(-1)
    res_nce = infonce_eig_bound(log_p, theta, y)
    assert abs(float(res_nce["eig"]) - infonce_enum) <= 4.0 * float(res_nce["se"])
    res_nwj = nwj_eig_bound(lambda th, yy: 1.0 + log_p(th, yy) - math.log(0.5), theta, y)
    assert abs(float(res_nwj["eig"]) - eig_exact) <= 4.0 * float(res_nwj["se"])


def test_linear_gaussian_oracle_201c():
    g = torch.Generator().manual_seed(7)
    n = 100_000
    eig_true = 0.5 * math.log(2.0)
    t_nce = lambda th, yy: -0.5 * (yy - th).square().squeeze(-1)
    t_nwj = lambda th, yy: 1.0 - 0.5 * (yy - th).square().squeeze(-1) + 0.25 * yy.square().squeeze(-1) + 0.5 * math.log(2.0)
    for K in (2, 16):
        th = torch.randn((n, K, 1), generator=g, dtype=torch.float64)
        yy = th + torch.randn((n, K, 1), generator=g, dtype=torch.float64)
        r_nce = infonce_eig_bound(t_nce, th, yy)
        r_nwj = nwj_eig_bound(t_nwj, th, yy)
        assert abs(float(r_nwj["eig"]) - eig_true) <= 4.0 * float(r_nwj["se"])
        if K == 2:
            assert abs(float(r_nce["eig"]) - 0.1575231219) <= 4.0 * float(r_nce["se"])
        else:
            assert float(r_nce["eig"]) <= eig_true + 4.0 * float(r_nce["se"])


def test_cap_autograd_and_validation():
    g = torch.Generator().manual_seed(3)
    scores = torch.randn((50, 8, 8), generator=g, dtype=torch.float64)
    assert bool((_infonce_batch_terms(scores) <= math.log(8.0) + 1e-12).all())
    th = torch.randn((16, 4, 1), generator=g, dtype=torch.float64)
    yy = th + torch.randn((16, 4, 1), generator=g, dtype=torch.float64)
    for fn in (infonce_eig_bound, nwj_eig_bound):
        a = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        fn(lambda t, y: (a * t * y).squeeze(-1), th, yy)["eig"].backward()
        assert a.grad is not None and bool(torch.isfinite(a.grad))
    with pytest.raises(ValueError):
        nwj_eig_bound(lambda t, y: (t * y).squeeze(-1), th[:, :1, :], yy[:, :1, :])
