"""Common standardized maximin design over two scenarios by smoothed away-step Frank-Wolfe (P3_GATE §163-§164)."""
import torch

from torchoed import maximin_design


def main():
    F = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 0.0]],
                      [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [2.0, 0.0]]], dtype=torch.float64)
    result = {}
    for criterion in ("D", "A"):
        out = maximin_design(F, criterion, tol=1e-2)
        result[criterion] = out
        print(f"{criterion}: weights {[round(float(x), 4) for x in out['weights']]}, "
              f"worst standardized efficiency >= {out['worst_efficiency_lower']:.6f}, "
              f"certificate {out['ratio_bound']:.6f} ({out['reason']}, {out['iterations']} steps)")
    return result


if __name__ == "__main__":
    main()
