"""Resolvable alpha-design for 20 treatments in blocks of 4 with 2 replicates (P4_GATE §170)."""
import torch

from torchoed import alpha_design, block_design_diagnostics


def main() -> dict:
    result = alpha_design(20, 4, 2, generator=torch.Generator().manual_seed(0))
    dense = block_design_diagnostics(result["blocks"], 20)
    print(f"generating array (k x r): {result['alpha'].tolist()}")
    print("blocks (replicate: treatments):")
    for replicate, block in zip(result["replicate"].tolist(), result["blocks"].tolist()):
        print(f"  {replicate}: {block}")
    print(f"A-efficiency {result['A_efficiency']:.10f} (dense check {dense['A_efficiency']:.10f})")
    print(f"upper bound {result['upper_bound']:.10f}, ratio {result['ratio']:.6f}")
    return {"result": result, "dense": dense}


if __name__ == "__main__":
    main()
