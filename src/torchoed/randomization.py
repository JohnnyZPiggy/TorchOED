"""Permuted-block and stratified randomization (P10)."""

import torch


def _validate_ratio_blocks(ratio: tuple[int, ...], block_sizes: tuple[int, ...]) -> tuple[list[int], list[int], int]:
    r_list, b_list = list(ratio), list(block_sizes)
    if not r_list or any(type(v) is not int or v < 1 for v in r_list):
        raise ValueError("ratio must be a non-empty sequence of positive ints")
    r_sum = sum(r_list)
    if not b_list or any(type(b) is not int or b < 1 or b % r_sum != 0 for b in b_list):
        raise ValueError("block_sizes must be positive integer multiples of sum(ratio)")
    return r_list, b_list, r_sum


def block_randomization(
    n: int, ratio: tuple[int, ...] = (1, 1), block_sizes: tuple[int, ...] = (4,), *, generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Generate a permuted-block randomization sequence of length ``n``."""
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive int")
    r_list, b_list, r_sum = _validate_ratio_blocks(ratio, block_sizes)
    base = {b: torch.tensor([a for a, ra in enumerate(r_list) for _ in range(b * ra // r_sum)], dtype=torch.long) for b in set(b_list)}
    assigns, blocks, sizes = [], [], []
    count, blk_idx, num_sizes = 0, 0, len(b_list)
    while count < n:
        b = b_list[int(torch.randint(num_sizes, (1,), generator=generator).item())]
        perm = base[b][torch.randperm(b, generator=generator)]
        take = min(b, n - count)
        assigns.append(perm[:take])
        blocks.append(torch.full((take,), blk_idx, dtype=torch.long))
        sizes.append(torch.full((take,), b, dtype=torch.long))
        count += take
        blk_idx += 1
    if blk_idx == 1:
        return {"assignment": assigns[0], "block": blocks[0], "block_size": sizes[0]}
    return {"assignment": torch.cat(assigns), "block": torch.cat(blocks), "block_size": torch.cat(sizes)}


def stratified_randomization(
    strata: torch.Tensor, ratio: tuple[int, ...] = (1, 1), block_sizes: tuple[int, ...] = (4,), *, generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Generate independent permuted-block sequences per stratum in order of first label appearance."""
    if (not isinstance(strata, torch.Tensor) or strata.ndim != 1 or strata.shape[0] < 1
            or strata.is_floating_point() or strata.is_complex() or strata.dtype == torch.bool):
        raise ValueError("strata must be a non-empty 1-D integer tensor")
    _validate_ratio_blocks(ratio, block_sizes)
    n = int(strata.shape[0])
    assignment, block, stratum_block_index = torch.empty(n, dtype=torch.long), torch.empty(n, dtype=torch.long), torch.empty(n, dtype=torch.long)
    seen: list[int] = list(dict.fromkeys(strata.tolist()))
    offset = 0
    for label in seen:
        pos = torch.nonzero(strata == label, as_tuple=False).squeeze(-1)
        res = block_randomization(int(pos.shape[0]), ratio=ratio, block_sizes=block_sizes, generator=generator)
        assignment[pos], stratum_block_index[pos] = res["assignment"], res["block"]
        block[pos] = res["block"] + offset
        offset += int(res["block"][-1].item()) + 1
    return {"assignment": assignment, "block": block, "stratum_block_index": stratum_block_index}
