"""Exact D-optimal designs on the 2^3 corners for the main-effects model."""
from itertools import product
import math

import torch

from torchoed import d_optimal_design


def main():
    F = torch.tensor([(1, *x) for x in product((-1, 1), repeat=3)], dtype=torch.float64)
    result = {}
    for n in (4, 5, 6, 7):
        design = d_optimal_design(F, n, generator=torch.Generator().manual_seed(0))
        det = round(math.exp(design["objective"]))
        result[n] = {"ids": sorted(design["ids"].tolist()), "det": det}
        print(f"n={n}: runs {result[n]['ids']}, det(X'X) = {det}, optimum {256 * 2**(n - 4)}")
    return result


if __name__ == "__main__":
    main()
