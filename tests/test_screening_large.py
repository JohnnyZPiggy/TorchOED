import math
import time

import torch

from torchoed.approximate import approximate_design
from torchoed.certificates.screening import screen_d


def test_screen_d_large_oracle() -> None:
    g = torch.Generator().manual_seed(1475)
    m, p = 250_000, 5
    F = torch.randn(m, p, generator=g, dtype=torch.float64)
    w = torch.full((m,), 1.0 / m, dtype=torch.float64)

    mask = screen_d(F, w)

    M = torch.einsum("ni,nj,n->ij", F, F, w)
    M_inv = torch.linalg.inv(M)
    d = ((F @ M_inv) * F).sum(dim=1) / p
    e = max(0.0, float(d.max()) - 1.0)
    pe = p * e
    theta = 2.0 * (1.0 + e) / (2.0 + pe + math.sqrt(pe * (4.0 + pe - 4.0 / p)))
    expected = d < theta * (1.0 - 1e-9)

    assert torch.equal(mask, expected)


def test_away_screened_large_end_to_end() -> None:
    g = torch.Generator().manual_seed(1475)
    m, p = 250_000, 5
    F = torch.randn(m, p, generator=g, dtype=torch.float64)

    t0 = time.perf_counter()
    res_screened = approximate_design(F, "D", method="away", screen_every=10, tol=1e-6)
    t_screened = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_unscreened = approximate_design(F, "D", method="away", screen_every=0, tol=1e-6)
    t_unscreened = time.perf_counter() - t0

    assert abs(float(res_screened["value"]) - float(res_unscreened["value"])) <= 1e-8
    print(f"screened={t_screened:.3f}s unscreened={t_unscreened:.3f}s")
