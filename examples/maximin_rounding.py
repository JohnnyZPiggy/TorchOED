"""Round common maximin weights to n runs with the finite-scenario certificate of P3_GATE section 165."""
import torch

from torchoed import maximin_rounding


def main():
    F = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 0.0]],
                      [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [2.0, 0.0]]], dtype=torch.float64)
    weights = torch.tensor([1 / 3, 1 / 3, 1 / 6, 1 / 6], dtype=torch.float64)
    result = {}
    for n in (4, 6):
        for criterion in ("D", "A"):
            out = maximin_rounding(F, weights, n, criterion)
            result[(n, criterion)] = out
            print(f"n={n} {criterion}: counts {out['counts'].tolist()}, r={out['r']:.6f}, "
                  f"ratio_bound={out['ratio_bound']:.6f} (direct {out['ratio_bound_direct']:.6f}, "
                  f"transferred from weights {out['ratio_bound_weights']:.6f})")
    return {"F": F, "weights": weights, "result": result}


if __name__ == "__main__":
    main()
