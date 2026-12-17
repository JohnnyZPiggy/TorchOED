import math
import pytest
import torch

from torchoed.approximate import approximate_design
from torchoed.certificates.robust import _tangent_dual, box_a_bound, box_hessian_bounds
from torchoed.robust import box_maximin_design


def _mm_fj(x: torch.Tensor, b: float) -> tuple[torch.Tensor, torch.Tensor]:
    bx = b + x
    F = torch.stack([x / bx, -x / (bx * bx)], dim=-1)
    J = torch.stack([-x / (bx * bx), 2.0 * x / (bx**3)], dim=-1).unsqueeze(-1)
    return F, J


def _exp_fj(x: torch.Tensor, b: float) -> tuple[torch.Tensor, torch.Tensor]:
    eb = torch.exp(-b * x)
    F = torch.stack([eb, -x * eb], dim=-1)
    J = torch.stack([-x * eb, (x * x) * eb], dim=-1).unsqueeze(-1)
    return F, J


def test_tangent_dual_diagonal_oracle_289e() -> None:
    F0 = torch.eye(2, dtype=torch.float64)
    J0 = torch.tensor([[[1.0], [0.0]], [[0.0], [-1.0]]], dtype=torch.float64)
    H = torch.zeros(2, dtype=torch.float64)
    w = torch.tensor([0.5, 0.5], dtype=torch.float64)
    td = _tangent_dual(F0, J0, w)
    assert td is not None
    Z0, Zs = td
    assert torch.allclose(Z0, 2.0 * torch.eye(2, dtype=torch.float64), atol=1e-12, rtol=0.0)
    assert torch.allclose(Zs[0], torch.diag(torch.tensor([-2.0, 2.0], dtype=torch.float64)), atol=1e-12, rtol=0.0)
    scaled_gaps = []
    for R in (1e-2, 1e-3):
        res = box_a_bound(F0, J0, H, w, torch.tensor([R], dtype=torch.float64), second_order=True, tangent_dual=True)
        exact = -math.log(1.0 + R * R)
        assert res["l_a_tangent"] <= exact + 1e-12
        scaled_gaps.append((exact - res["l_a_tangent"]) / (R * R))
    assert abs(scaled_gaps[0] - scaled_gaps[1]) / max(scaled_gaps) < 0.2
    with pytest.raises(ValueError):
        box_a_bound(F0, J0, H, w, torch.tensor([1e-2], dtype=torch.float64), second_order=False, tangent_dual=True)


def test_tangent_derivative_oracle_mm() -> None:
    x = torch.arange(1, 401, dtype=torch.float64) / 400.0
    b0, eps = 0.55, 1e-5
    F0, J0 = _mm_fj(x, b0)
    w_star = approximate_design(F0, "A", tol=1e-13)["weights"]
    td = _tangent_dual(F0, J0, w_star)
    assert td is not None
    _, Zs = td
    Fp, _ = _mm_fj(x, b0 + eps)
    Fm, _ = _mm_fj(x, b0 - eps)
    vp = approximate_design(Fp, "A", tol=1e-13)["weights"]
    vm = approximate_design(Fm, "A", tol=1e-13)["weights"]
    Zp = torch.linalg.inv(Fp.T @ (vp[:, None] * Fp))
    Zm = torch.linalg.inv(Fm.T @ (vm[:, None] * Fm))
    fd = (Zp - Zm) / (2.0 * eps)
    rel = (Zs[0] - fd).norm().item() / fd.norm().item()
    assert rel <= 1e-4, f"rel err={rel}"


def test_tangent_dual_validity_30_boxes() -> None:
    g = torch.Generator().manual_seed(289)
    for idx in range(30):
        is_mm = idx < 15
        m = int(torch.randint(3, 6, (1,), generator=g).item())
        x = torch.sort(0.05 + 0.95 * torch.rand(m, generator=g, dtype=torch.float64)).values
        b_c = float(0.15 + 1.8 * torch.rand(1, generator=g, dtype=torch.float64).item())
        rel_r = float(10.0 ** (-3.0 + 2.3 * torch.rand(1, generator=g, dtype=torch.float64).item()))
        r = min(rel_r * b_c, 0.5 * (b_c - 0.05))
        lo = torch.tensor([1.0, b_c - r], dtype=torch.float64)
        hi = torch.tensor([1.0, b_c + r], dtype=torch.float64)
        H = box_hessian_bounds("michaelis_menten" if is_mm else "exp_decay", x, lo, hi)
        fj = _mm_fj if is_mm else _exp_fj
        F0, J0 = fj(x, b_c)
        w = torch.rand(m, generator=g, dtype=torch.float64) + 0.1
        w = w / w.sum()
        res = box_a_bound(F0, J0, H, w, torch.tensor([r], dtype=torch.float64), second_order=True, tangent_dual=True)
        grid = torch.linspace(b_c - r, b_c + r, 201, dtype=torch.float64)
        true_inf = float("inf")
        prev_w = None
        for b in grid.tolist():
            Fb, _ = fj(x, b)
            phi_w = torch.linalg.inv(Fb.T @ (w[:, None] * Fb)).trace().item()
            opt = approximate_design(Fb, "A", tol=1e-12, initial_weights=prev_w)
            prev_w = opt["weights"]
            true_inf = min(true_inf, math.log(-float(opt["value"]) / phi_w))
        assert res["l_a_tangent"] <= true_inf + 1e-9, f"box {idx}: {res['l_a_tangent']} > {true_inf}"


def test_tangent_dual_order_and_tightness_mm() -> None:
    x = torch.arange(1, 401, dtype=torch.float64) / 400.0
    b0 = 0.55
    F0, J0 = _mm_fj(x, b0)
    w_star = approximate_design(F0, "A", tol=1e-12)["weights"]
    log_rs, log_gaps = [], []
    for k in range(6, 11):
        r = 0.45 / (2**k)
        lo = torch.tensor([1.0, b0 - r], dtype=torch.float64)
        hi = torch.tensor([1.0, b0 + r], dtype=torch.float64)
        H = box_hessian_bounds("michaelis_menten", x, lo, hi)
        res = box_a_bound(F0, J0, H, w_star, torch.tensor([r], dtype=torch.float64), second_order=True, tangent_dual=True)
        grid = torch.linspace(b0 - r, b0 + r, 2001, dtype=torch.float64)
        true_inf = float("inf")
        prev_w = w_star
        for b in grid.tolist():
            Fb, _ = _mm_fj(x, b)
            phi_w = torch.linalg.inv(Fb.T @ (w_star[:, None] * Fb)).trace().item()
            opt = approximate_design(Fb, "A", tol=1e-12, initial_weights=prev_w)
            prev_w = opt["weights"]
            true_inf = min(true_inf, math.log(-float(opt["value"]) / phi_w))
        gap = true_inf - res["l_a_tangent"]
        assert gap >= -1e-9
        log_rs.append(math.log(r))
        log_gaps.append(math.log(max(gap, 1e-30)))
    xs, ys = torch.tensor(log_rs), torch.tensor(log_gaps)
    slope = (((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()).square().sum())).item()
    assert slope >= 1.8, f"slope={slope}"
    r8 = 0.45 / (2**8)
    H8 = box_hessian_bounds("michaelis_menten", x, torch.tensor([1.0, b0 - r8], dtype=torch.float64), torch.tensor([1.0, b0 + r8], dtype=torch.float64))
    w3 = torch.zeros_like(x)
    w3[[54, 102, 399]] = 1.0 / 3.0
    res8 = box_a_bound(F0, J0, H8, w3, torch.tensor([r8], dtype=torch.float64), second_order=True, tangent_dual=True)
    assert res8["l_a_tangent"] > res8["l_a_second_order"]


def test_box_maximin_a_whiten_uses_289() -> None:
    x = torch.arange(1, 101, dtype=torch.float64) / 100.0

    def features(th: torch.Tensor) -> torch.Tensor:
        bx = th[0] + x
        return torch.stack([x / bx, -x / (bx * bx)], dim=-1)

    def hess(lo: torch.Tensor, _hi: torch.Tensor) -> torch.Tensor:
        bx = lo[0] + x
        return torch.hypot(2.0 * x / (bx**3), 6.0 * x / (bx**4))

    res = box_maximin_design(
        features,
        hess,
        torch.tensor([0.5], dtype=torch.float64),
        torch.tensor([0.6], dtype=torch.float64),
        criterion="A",
        whiten=True,
        master="interior",
        eps=0.1,
    )
    assert res["reason"] == "certified"
    assert float(res["lower"]) <= float(res["upper"])
    w = res["weights"]
    assert isinstance(w, torch.Tensor)
    grid = torch.linspace(0.5, 0.6, 2001, dtype=torch.float64)
    worst = float("inf")
    prev_w = None
    for b in grid.tolist():
        Fb = features(torch.tensor([b], dtype=torch.float64))
        phi_w = torch.linalg.inv(Fb.T @ (w[:, None] * Fb)).trace().item()
        opt = approximate_design(Fb, "A", tol=1e-12, initial_weights=prev_w)
        prev_w = opt["weights"]
        worst = min(worst, math.log(-float(opt["value"]) / phi_w))
    assert float(res["lower"]) <= worst + 1e-9
