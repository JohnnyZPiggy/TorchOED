"""Measure §246 Q3 on the nine specified CPU configurations."""

import platform
import time

import torch

from torchoed import approximate_design
from torchoed.certificates.finite import _mixed_precision_certificate
from torchoed.operators.information import _gram_float32


def timed(fn):
    start = time.perf_counter()
    output = fn()
    return time.perf_counter() - start, output


def main():
    torch.set_num_threads(1)
    print(f"Python {platform.python_version()}; torch {torch.__version__}; CPU, one torch thread.")
    print()
    print("| m | Chunk | c | eta bound | True eta | Float32 assembly (s) | Float64 Gram (s) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    loss = None
    for m in (10_000, 100_000, 1_000_000):
        rng = torch.Generator().manual_seed(246)
        F = torch.randn(m, 10, dtype=torch.float64, generator=rng)
        w = F.new_full((m,), 1 / m)
        for chunk in (256, 4096, 65536):
            seconds64, M = timed(lambda: F.mT @ (w[:, None] * F))
            seconds32, (H, c) = timed(lambda: _gram_float32(F, w, chunk))
            L = torch.linalg.cholesky(H)
            left = torch.linalg.solve_triangular(L, H - M, upper=False)
            relative = torch.linalg.solve_triangular(L, left.mT, upper=False).mT
            eta = float(torch.linalg.matrix_norm(relative, ord=2))
            result = _mixed_precision_certificate(F, H, c)
            print(f"| {m} | {chunk} | {c:.8g} | {result['eta_bar']:.8g} | {eta:.8g} | "
                  f"{seconds32:.8g} | {seconds64:.8g} |", flush=True)
            if m == 1_000_000 and chunk == 4096:
                d_max = (F.mT * torch.linalg.solve(M, F.mT)).sum(0).max()
                loss = float(10 / d_max) - result["d_efficiency_bound"]
    print(f"\nCertified loss at m = 10⁶, chunk 4096 (uniform weights): {loss:.8g}.")
    rng = torch.Generator().manual_seed(246)
    F = torch.randn(100_000, 10, dtype=torch.float64, generator=rng)
    design = approximate_design(F, "D", tol=1e-8)
    H, c = _gram_float32(F, design["weights"])
    lower = _mixed_precision_certificate(F, H, c)["d_efficiency_bound"]
    exact = design["efficiency_bound"]
    print(f"\nAt m = 100,000, chunk 4096, D solver used {design['iterations']} iterations. "
          f"Float64 bound {exact:.12f}; mixed precision bound {lower:.12f}; loss {exact - lower:.8g}.")


if __name__ == "__main__":
    main()
