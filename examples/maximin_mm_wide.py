"""Michaelis-Menten standardized maximin D-optimal design on b in [1/10, 1] (P9 §178)."""
import math
import torch
from torchoed import maximin_design

R_STAR = 0.8392481081545345
REF_SUPPORT = (0.1370488840391003, 0.2568838767596010, 1.0)
REF_WEIGHTS = (0.2948475972278508, 0.2143090472459955, 0.4908433555261537)


def _eval_R(x: torch.Tensor, w: torch.Tensor) -> float:
    nz = w > 0
    xn, wn = x[nz], w[nz]
    rmin = float("inf")
    for b in torch.linspace(0.1, 1.0, 10_000, dtype=torch.float64).split(1000):
        d = b[:, None] + xn[None, :]
        f1 = xn[None, :] / d
        f2 = -f1 / d
        m11 = (f1 * f1 * wn).sum(1)
        m12 = (f1 * f2 * wn).sum(1)
        m22 = (f2 * f2 * wn).sum(1)
        det = (m11 * m22 - m12 * m12).clamp(min=1e-300)
        cb = -(math.log(64.0) + 2.0 * b.log() + 6.0 * (b + 1.0).log())
        rmin = min(rmin, float(torch.exp(0.5 * (det.log() - cb)).min().item()))
    return rmin


def main() -> dict:
    x = torch.arange(1, 401, dtype=torch.float64) / 400.0
    b = torch.tensor([0.1, 1.0], dtype=torch.float64)
    denom = b[:, None] + x[None, :]
    f1 = x[None, :] / denom
    F = torch.stack([f1, -f1 / denom], dim=-1)
    r = maximin_design(F, "D", tol=1e-7, max_iter=10_000)
    w = r["weights"]
    clusters, masses = [], []
    for i in (w > 1e-4).nonzero(as_tuple=False).flatten().tolist():
        xi, wi = x[i].item(), w[i].item()
        if clusters and xi - clusters[-1][-1] <= 0.01:
            clusters[-1].append(xi); masses[-1].append(wi)
        else:
            clusters.append([xi]); masses.append([wi])
    support = [sum(c * m for c, m in zip(cs, ms)) / sum(ms) for cs, ms in zip(clusters, masses)]
    cluster_masses = [sum(ms) for ms in masses]
    R = _eval_R(x, w)
    ratio_bound = float(r["ratio_bound"])
    print("support_clusters:", [(round(s, 8), round(m, 8)) for s, m in zip(support, cluster_masses)])
    print(f"ratio_bound={ratio_bound:.10f} R={R:.12f}")
    print(f"ref_178: R*_Theta={R_STAR:.16f} support={REF_SUPPORT} weights={REF_WEIGHTS}")
    return {"support": support, "masses": cluster_masses, "ratio_bound": ratio_bound, "R": R, "iterations": r["iterations"], "reason": r["reason"]}


if __name__ == "__main__":
    main()
