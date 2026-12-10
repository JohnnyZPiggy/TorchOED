"""Tests for group-sequential boundaries, power, and inflation (§213)."""

import math
import torch

from torchoed.group_sequential import group_sequential_bounds, group_sequential_inflation, group_sequential_power


def test_section_213_oracle() -> None:
    t3 = torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float64)
    of3, p3 = group_sequential_bounds(t3, 0.025, "OF"), group_sequential_bounds(t3, 0.025, "P")
    torch.testing.assert_close(of3["bounds"], torch.tensor([3.71030287, 2.51142748, 1.99304748], dtype=torch.float64), atol=1e-7, rtol=0.0)
    torch.testing.assert_close(p3["bounds"], torch.tensor([2.27942824, 2.29491113, 2.29593958], dtype=torch.float64), atol=1e-7, rtol=0.0)
    assert abs(group_sequential_inflation(of3["bounds"], t3, 0.025, 0.9) - 1.011853) <= 1e-6
    assert abs(group_sequential_inflation(p3["bounds"], t3, 0.025, 0.9) - 1.154220) <= 1e-6
    of5 = group_sequential_bounds(torch.arange(1, 6, dtype=torch.float64) / 5.0, 0.025, "OF")
    torch.testing.assert_close(of5["bounds"], torch.tensor([4.87688, 3.35701, 2.68028, 2.28982, 2.03103], dtype=torch.float64), atol=1e-5, rtol=0.0)


def test_exact_k1() -> None:
    t1 = torch.tensor([1.0], dtype=torch.float64)
    res = group_sequential_bounds(t1, 0.025, "OF")
    z975 = float(torch.special.ndtri(torch.tensor(0.975, dtype=torch.float64)))
    assert abs(float(res["bounds"][0]) - z975) <= 1e-12
    assert abs(float(group_sequential_power(res["bounds"], t1, 2.5)["power"]) - float(torch.special.ndtr(torch.tensor(2.5 - z975, dtype=torch.float64)))) <= 1e-12
    assert abs(group_sequential_inflation(res["bounds"], t1, 0.025, 0.9) - 1.0) <= 1e-10


def test_independent_midpoint_certificate_and_derivative() -> None:
    t3 = torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float64)
    of3 = group_sequential_bounds(t3, 0.025, "OF")
    c, gl_surv = of3["bounds"], 1.0 - float(of3["cumulative_alpha"][-1])
    L, m_per = 8.0, 60
    rhos, vs = [0.0, math.sqrt(0.5), math.sqrt(2.0 / 3.0), 0.0], [1.0, math.sqrt(0.5), math.sqrt(1.0 / 3.0), 1.0]
    ws, hs = [float(c[k]) + L for k in range(3)], []
    phi = lambda z: (2.0 * math.pi) ** -0.5 * torch.exp(-0.5 * z * z)
    u = g_w = torch.empty(0, dtype=torch.float64)
    for k in range(3):
        nk = max(1, math.ceil(m_per * ws[k]))
        hk = ws[k] / nk
        hs.append(hk)
        z = -L + (torch.arange(nk, dtype=torch.float64) + 0.5) * hk
        u, g_w = (z, hk * phi(z)) if k == 0 else (z, hk * (phi((z[:, None] - rhos[k] * u[None, :]) / vs[k]) / vs[k] @ g_w))
    prod_a = math.prod(1.0 / (math.sqrt(2.0 * math.pi) * vs[k]) for k in range(3))
    d_js = [prod_a * (1.0 / vs[j] ** 2 + (2.0 * rhos[j + 1] / (math.e * vs[j] * vs[j + 1]) + (rhos[j + 1] / vs[j + 1]) ** 2 if j < 2 else 0.0)) for j in range(3)]
    bound = math.prod(ws) * sum(hs[j] ** 2 * d_js[j] for j in range(3)) / 24.0 + 3.0 * float(torch.special.ndtr(torch.tensor(-L, dtype=torch.float64)))
    print(f"midpoint_err={abs(gl_surv - float(g_w.sum())):.3e} bound={bound:.3e}")
    assert abs(gl_surv - float(g_w.sum())) <= bound
    h_fd = 1e-5
    pw = group_sequential_power(c, t3, 3.26)
    fd = (float(group_sequential_power(c, t3, 3.26 + h_fd)["power"]) - float(group_sequential_power(c, t3, 3.26 - h_fd)["power"])) / (2.0 * h_fd)
    assert abs(float(pw["dpower_dmu"]) - fd) <= 1e-7
