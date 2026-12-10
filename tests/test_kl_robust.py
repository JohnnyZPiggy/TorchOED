"""§186 oracle and inner-problem tests for kl_robust_design."""
import math
import pytest
import torch

from torchoed.solvers.kl_robust import _kl_ball_prox, _scenario_stats, _worst_prior, kl_robust_design


def _mm_oracle_instance():
    xs = torch.tensor([0.1, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack([torch.stack([xs / (b + xs), -xs / (b + xs) ** 2], dim=1) for b in (0.2, 1.0)])
    c = torch.tensor([math.log(max((F[j, i, 0] * F[j, k, 1] - F[j, i, 1] * F[j, k, 0]).item() ** 2
                                   for i in range(3) for k in range(i + 1, 3)) / 4.0) for j in range(2)], dtype=torch.float64)
    return F, torch.tensor([0.5, 0.5], dtype=torch.float64), c


ORACLE = [
    (0.0, (0.3166053967548717, 0.2289882557652992, 0.4544063474798291), (0.5, 0.5), -0.1446388951909965),
    (0.01, (0.2707897645107602, 0.2733482729704311, 0.4558619625188087), (0.4294074297265057, 0.5705925702734943), -0.1475697565300929),
    (0.1, (0.2667413669560283, 0.2771318080419007, 0.4561268250020709), (0.4233949472713471, 0.5766050527286529), -0.1475887120632307),
]


@pytest.mark.parametrize("rho,w_star,pi_star,tau_star", ORACLE)
def test_mm_oracle_certificate_and_solver(rho, w_star, pi_star, tau_star):
    F, q, c = _mm_oracle_instance()
    l, d = _scenario_stats(F, torch.tensor(w_star, dtype=torch.float64), c)
    pi, val = _worst_prior(l, q, rho)
    assert abs(val - tau_star) <= 1e-10
    assert float((pi * l).sum() + (pi @ d).max().log()) >= tau_star - 1e-12
    pi_cert = torch.tensor(pi_star, dtype=torch.float64) if rho == 0.1 else pi
    assert tau_star - 1e-12 <= float((pi_cert * l).sum() + (pi_cert @ d).max().log()) <= tau_star + 1e-9
    res = kl_robust_design(F, q, rho, c=c, steps=2000)
    assert res["value"] <= tau_star + 1e-10 <= res["upper"] + 1e-10


def test_worst_prior_inner_problem():
    g = torch.Generator().manual_seed(0)
    for idx in range(20):
        K = 2 + (idx % 4)
        l = torch.randn(K, dtype=torch.float64, generator=g)
        q = torch.rand(K, dtype=torch.float64, generator=g) + 0.1
        q /= q.sum()
        rho = 0.0 if idx == 0 else (20.0 if idx == 1 else float(torch.rand(1, generator=g).item() * 0.5))
        pi, _ = _worst_prior(l, q, rho)
        assert bool((pi >= -1e-15).all()) and abs(float(pi.sum()) - 1.0) <= 1e-12
        nz = pi > 0
        assert float((pi[nz] * (pi[nz].log() - q[nz].log())).sum()) <= rho + 1e-12
        val, feasible = float((pi * l).sum()), 0
        for _ in range(2000):
            if feasible >= 200:
                break
            p = torch.rand(K, dtype=torch.float64, generator=g)
            p /= p.sum()
            if float((p * (p.log() - q.log())).sum()) <= rho:
                feasible += 1
                assert val <= float((p * l).sum()) + 1e-12


def test_limits_and_validation():
    F, q, c = _mm_oracle_instance()
    for rho, expect in ((0.0, lambda l: float((q * l).sum())), (50.0, lambda l: float(l.min()))):
        r = kl_robust_design(F, q, rho, c=c, steps=50)
        assert abs(r["value"] - expect(_scenario_stats(F, r["weights"], c)[0])) <= 1e-12
    for kw in ({"prior": torch.tensor([0.0, 1.0], dtype=torch.float64)}, {"rho": -0.1}, {"delta": 0.0}, {"steps": 0}):
        with pytest.raises(ValueError):
            kl_robust_design(F, kw.get("prior", q), kw.get("rho", 0.1), delta=kw.get("delta", 1e-3), steps=kw.get("steps", 10))
    with pytest.raises(ValueError):
        kl_robust_design(F, q, 0.1, method="unknown")


def test_kl_ball_prox_oracle():
    q_ex = torch.tensor([0.5, 0.5], dtype=torch.float64)
    lam_ex = torch.tensor([0.8, 0.2], dtype=torch.float64)
    rho_ex = (2.0 / 3.0) * math.log(4.0 / 3.0) + (1.0 / 3.0) * math.log(2.0 / 3.0)
    pi_ex = _kl_ball_prox(torch.zeros(2, dtype=torch.float64), lam_ex, q_ex, rho_ex)
    assert float((pi_ex - torch.tensor([2.0 / 3.0, 1.0 / 3.0], dtype=torch.float64)).abs().max()) <= 1e-12

    g = torch.Generator().manual_seed(194)
    ts = torch.linspace(0.0, 1.0, 10_000, dtype=torch.float64)
    rhos = (1e-3, 1e-1, 1.0)
    for idx in range(50):
        K = 2 + (idx % 5)
        rho = rhos[idx % 3]
        a = torch.randn(K, dtype=torch.float64, generator=g)
        lam = torch.rand(K, dtype=torch.float64, generator=g) + 0.05
        lam /= lam.sum()
        q = torch.rand(K, dtype=torch.float64, generator=g) + 0.05
        q /= q.sum()
        pi = _kl_ball_prox(a, lam, q, rho)
        log_q, log_lam = q.log(), lam.log()
        kl_pi = float((pi * (pi.log() - log_q)).sum())
        assert kl_pi <= rho + 1e-12
        obj_pi = float((a * pi).sum() + (pi * (pi.log() - log_lam)).sum())
        h = log_lam - log_q - a
        zt = log_q[None, :] + ts[:, None] * h[None, :]
        lpt = zt - torch.logsumexp(zt, dim=1, keepdim=True)
        pt = lpt.exp()
        klt = (pt * (lpt - log_q[None, :])).sum(dim=1)
        feas_t = klt <= rho
        if bool(feas_t.any()):
            obj_t = (pt[feas_t] * a[None, :]).sum(dim=1) + (pt[feas_t] * (lpt[feas_t] - log_lam[None, :])).sum(dim=1)
            assert obj_pi <= float(obj_t.min()) + 1e-12
        exp_samp = -torch.rand(200, K, dtype=torch.float64, generator=g).clamp_min(1e-12).log()
        diri = exp_samp / exp_samp.sum(dim=1, keepdim=True)
        s = torch.rand(200, 1, dtype=torch.float64, generator=g)
        mix = (1.0 - s) * q[None, :] + s * diri
        kl_m = (mix * (mix.log() - log_q[None, :])).sum(dim=1)
        feas_m = kl_m <= rho
        if bool(feas_m.any()):
            obj_m = (mix[feas_m] * a[None, :]).sum(dim=1) + (mix[feas_m] * (mix[feas_m].log() - log_lam[None, :])).sum(dim=1)
            assert obj_pi <= float(obj_m.min()) + 1e-12


@pytest.mark.parametrize("rho", (0.01, 0.1))
def test_mirror_prox_certificate_agreement_and_speed(rho):
    F, q, c = _mm_oracle_instance()
    mp = kl_robust_design(F, q, rho, c=c, steps=5000, method="mirror_prox", tol=1e-4)
    sg = kl_robust_design(F, q, rho, c=c, steps=20000)
    assert mp["value"] <= mp["upper"] + 1e-12
    assert mp["upper"] - mp["value"] <= 1e-4
    assert max(mp["value"], sg["value"]) <= min(mp["upper"], sg["upper"]) + 1e-12
    assert mp["iterations"] < 20000
    assert sg["upper"] - sg["value"] > 1e-4 or mp["iterations"] < sg["iterations"]
