"""§180 three-candidate Michaelis-Menten oracle tests for maximin_certificate and maximin_design."""
import math
import torch
from torchoed import maximin_certificate, maximin_design

B = (0.2, 1.0)
X = (0.1, 0.5, 1.0)
C_EXACT = (math.log(625.0 / 5184.0), math.log(1.0 / 5184.0))
W_STAR = torch.tensor(
    [0.266741366956028302629657022120, 0.277131808041900749945305737804, 0.456126825002070947425037240076],
    dtype=torch.float64,
)
LAM_STAR = torch.tensor(
    [0.423394947271347100958979418226, 0.576605052728652899041020581774],
    dtype=torch.float64,
)
TAU_STAR = -0.147588712063230685
R_STAR = math.exp(TAU_STAR)


def _mm_features() -> torch.Tensor:
    return torch.tensor(
        [[[x / (b + x), -x / (b + x) ** 2] for x in X] for b in B],
        dtype=torch.float64,
    )


def test_mm_oracle_certificate():
    cert = maximin_certificate(_mm_features(), W_STAR, "D", lam=LAM_STAR)
    for got, ref in zip(cert["local_values"].tolist(), C_EXACT):
        assert abs(got - ref) <= 1e-12
    assert abs(float(cert["worst_efficiency_lower"]) - R_STAR) <= 1e-12
    assert float(cert["ratio_bound"]) >= 1.0 - 1e-12


def test_mm_oracle_bruteforce_cauchy_binet():
    dets = []
    for b in B:
        f = [(x / (b + x), -x / (b + x) ** 2) for x in X]
        d01 = (f[0][0] * f[1][1] - f[0][1] * f[1][0]) ** 2
        d02 = (f[0][0] * f[2][1] - f[0][1] * f[2][0]) ** 2
        d12 = (f[1][0] * f[2][1] - f[1][1] * f[2][0]) ** 2
        dets.append((d01, d02, d12))
    best = -math.inf
    for i in range(1, 399):
        w0 = i / 400.0
        for j in range(1, 400 - i):
            w1, w2 = j / 400.0, (400 - i - j) / 400.0
            val = min(
                0.5 * (math.log(w0 * w1 * d01 + w0 * w2 * d02 + w1 * w2 * d12) - c)
                for (d01, d02, d12), c in zip(dets, C_EXACT)
            )
            if val > best:
                best = val
    assert TAU_STAR - 1e-3 <= best <= TAU_STAR + 1e-12


def test_mm_oracle_optimizer():
    r = maximin_design(_mm_features(), "D", tol=1e-6, max_iter=5000)
    assert R_STAR - 1e-5 <= float(r["worst_efficiency_lower"]) <= R_STAR + 1e-12
    assert (r["weights"] - W_STAR).abs().max().item() <= 1e-3
