"""Tests for gate §274 finite-shot Bayes-risk interval and measurement allocation (#1914)."""
import itertools, math
import pytest, torch
from torchoed.quantum import affine_outcomes, finite_shot_allocation, pauli_settings

D, C = torch.float64, torch.complex128


def _noisy_channel_and_confusion() -> tuple[torch.Tensor, torch.Tensor]:
    g, d = 0.1, 0.02
    k_ad = torch.tensor([[[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]], [[0.0, math.sqrt(g)], [0.0, 0.0]]], dtype=C)
    paulis = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=C)
    k_dep = torch.tensor([math.sqrt(1.0 - 0.75 * d)] + [math.sqrt(0.25 * d)] * 3, dtype=C)[:, None, None] * paulis
    kraus = torch.einsum("aij,bjk->abik", k_dep, k_ad).reshape(-1, 2, 2)
    return kraus, torch.tensor([[0.98, 0.08], [0.02, 0.92]], dtype=D)


def test_oracle_274e_ideal():
    a, b = affine_outcomes(pauli_settings(1))
    for n, lo_ref, hi_ref in ((30, 9.0 / 77.0, 4.0 / 27.0), (300, 0.022959183673469388, 0.024691358024691357)):
        res = finite_shot_allocation(a, b, n, alpha=2.0)
        assert res["converged"] and abs(res["lower"] - lo_ref) <= 1e-12 and abs(res["upper"] - hi_ref) <= 1e-12
        assert (res["weights"] - 1.0 / 3.0).abs().max().item() <= 1e-9


def test_noisy_table():
    kraus, conf = _noisy_channel_and_confusion()
    a, b = affine_outcomes(pauli_settings(1), kraus=kraus, confusion=conf)
    assert torch.allclose(a, torch.tensor([0.53, 0.53, 0.5741], dtype=D), atol=1e-12, rtol=0.0)
    assert torch.allclose(b, torch.diag(torch.tensor([0.4183693344402766, 0.4183693344402766, 0.3969], dtype=D)), atol=1e-12, rtol=0.0)
    rows = [
        (30, 0.1393639155, 0.1830613150, (0.33458, 0.33458, 0.33084)),
        (300, 0.0336280357, 0.0362146788, (0.32873, 0.32873, 0.34253)),
        (3000, 0.0039161409, 0.0040141663, (0.32815, 0.32815, 0.34370)),
    ]
    for n, lo_ref, hi_ref, w_ref in rows:
        res = finite_shot_allocation(a, b, n, alpha=2.0)
        assert res["converged"] and abs(res["lower"] - lo_ref) <= 1e-9 and abs(res["upper"] - hi_ref) <= 1e-9
        assert (res["weights"] - torch.tensor(w_ref, dtype=D)).abs().max().item() <= 2e-5


def test_independent_exact_bayes_risk_n222():
    alpha = 2.0
    poch = lambda x, k: math.prod(x + i for i in range(k))
    mom = lambda p0, p1, p2: 0.0 if (p0 | p1 | p2) & 1 else poch(0.5, p0 // 2) * poch(0.5, p1 // 2) * poch(0.5, p2 // 2) / poch(alpha + 2.5, (p0 + p1 + p2) // 2)
    poly = {0: (0.25, -0.5, 0.25), 1: (0.5, 0.0, -0.5), 2: (0.25, 0.5, 0.25)}
    e_post = 0.0
    for k0, k1, k2 in itertools.product((0, 1, 2), repeat=3):
        pk, num = 0.0, [0.0, 0.0, 0.0]
        for p0, a0 in enumerate(poly[k0]):
            for p1, a1 in enumerate(poly[k1]):
                for p2, a2 in enumerate(poly[k2]):
                    c = a0 * a1 * a2
                    pk += c * mom(p0, p1, p2)
                    num[0] += c * mom(p0 + 1, p1, p2)
                    num[1] += c * mom(p0, p1 + 1, p2)
                    num[2] += c * mom(p0, p1, p2 + 1)
        e_post += sum(v * v for v in num) / pk
    exact_risk = 3.0 / (2.0 * alpha + 5.0) - e_post
    assert abs(exact_risk - 0.2666218669982253) <= 1e-12
    a, b = affine_outcomes(pauli_settings(1))
    res = finite_shot_allocation(a, b, 6, alpha=alpha)
    assert res["counts_lower"] <= exact_risk <= res["counts_upper"]


def test_fbar_quadrature_and_validation():
    integrate = pytest.importorskip("scipy.integrate")
    kraus, conf = _noisy_channel_and_confusion()
    a, b = affine_outcomes(pauli_settings(1), kraus=kraus, confusion=conf)
    b_norm = b.norm(dim=-1)
    for alpha in (1.5, 4.0):
        res = finite_shot_allocation(a, b, 100, alpha=alpha)
        nc = integrate.quad(lambda t: (1.0 - t * t) ** (alpha + 1.0), -1.0, 1.0, epsabs=1e-14, epsrel=1e-13)[0]
        fbar_q = torch.stack([
            (integrate.quad(lambda t, av=float(a[s]), bn=float(b_norm[s]): ((1.0 - t * t) ** (alpha + 1.0)) / ((av + bn * t) * (1.0 - av - bn * t)),
                            -1.0, 1.0, epsabs=1e-14, epsrel=1e-13)[0] / nc) * torch.outer(b[s], b[s])
            for s in range(3)
        ])
        h_mat = (2.0 * alpha * (alpha + 1.5) / (alpha - 1.0)) * torch.eye(3, dtype=D) + torch.einsum("s,sab->ab", res["counts"].to(D), fbar_q)
        l_ref = float(torch.linalg.inv(h_mat).diagonal().sum().item())
        assert abs(res["counts_lower"] - l_ref) / l_ref <= 1e-9
    with pytest.raises(ValueError):
        affine_outcomes(pauli_settings(2))
    with pytest.raises(ValueError):
        affine_outcomes(pauli_settings(1), confusion=torch.ones((3, 2), dtype=D) / 3.0)
    with pytest.raises(ValueError):
        finite_shot_allocation(a, b, 10, alpha=1.0)
    with pytest.raises(ValueError):
        finite_shot_allocation(a, b, 0, alpha=2.0)
