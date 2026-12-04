"""Cyclic BIBD, its efficiency factors and an intrablock analysis (John & Williams 1995, ch. 2)."""
import torch

from torchoed.analysis import intrablock_analysis
from torchoed.blocks import block_design_diagnostics, cyclic_block_design


def main():
    design = cyclic_block_design(7, [[0, 1, 3]])
    diag = block_design_diagnostics(design, 7)
    print(f"Fano plane: BIBD {diag['is_bibd']}, A = {diag['A_efficiency']:.6f}, "
          f"D = {diag['D_efficiency']:.6f}, E = {diag['E_efficiency']:.6f}")
    tau = torch.arange(7, dtype=torch.float64) - 3.0
    beta = torch.arange(7, dtype=torch.float64) * 0.5
    y = tau[design] + beta[:, None]
    fit = intrablock_analysis(y, design, 7)
    print("adjusted treatment effects:", [round(float(e), 6) for e in fit["effects"]])
    return diag, fit


if __name__ == "__main__":
    main()
