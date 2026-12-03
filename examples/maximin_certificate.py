"""Standardized maximin certificates of two common designs over two scenarios (P3_GATE §161–§162)."""
import torch

from torchoed import maximin_certificate


def main():
    F = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 0.0]],
                      [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [2.0, 0.0]]], dtype=torch.float64)
    designs = {"w": [0.5, 0.5, 0.0, 0.0], "v": [0.0, 0.5, 0.25, 0.25]}
    result = {}
    for name, weights in designs.items():
        w = torch.tensor(weights, dtype=torch.float64)
        for criterion in ("D", "A"):
            out = maximin_certificate(F, w, criterion)
            result[name, criterion] = (out["worst_efficiency_lower"], out["ratio_bound"])
            print(f"{name} {criterion}: worst standardized efficiency >= {out['worst_efficiency_lower']:.6f}, "
                  f"ratio to the maximin optimum >= {out['ratio_bound']:.6f}")
    return result


if __name__ == "__main__":
    main()
