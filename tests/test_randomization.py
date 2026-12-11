from collections import Counter
import math
import pytest
import torch

from torchoed.randomization import block_randomization, stratified_randomization


def test_block_randomization_exact_balance() -> None:
    for seed, (ratio, block_sizes, n) in enumerate([((1, 1), (2, 4, 6), 37), ((1, 2), (3, 6), 41), ((2, 1, 1), (4, 8), 53)]):
        res = block_randomization(n, ratio=ratio, block_sizes=block_sizes, generator=torch.Generator().manual_seed(seed + 10))
        a, b, s = res["assignment"], res["block"], res["block_size"]
        assert a.shape == b.shape == s.shape == (n,)
        r_sum = sum(ratio)
        for blk in range(int(b[-1].item()) + 1):
            mask = b == blk
            sz = int(s[mask][0].item())
            assert bool((s[mask] == sz).all())
            counts = [int((a[mask] == arm).sum().item()) for arm in range(len(ratio))]
            expected = [sz * ra // r_sum for ra in ratio]
            assert counts == expected if int(mask.sum().item()) == sz else all(c <= e for c, e in zip(counts, expected))


def test_block_randomization_uniformity_oracle() -> None:
    draws = 60_000
    g = torch.Generator().manual_seed(1500)
    seq_counts = Counter(tuple(block_randomization(4, (1, 1), (4,), generator=g)["assignment"].tolist()) for _ in range(draws))
    assert len(seq_counts) == 6
    se6 = math.sqrt((1.0 / 6.0) * (5.0 / 6.0) / draws)
    assert all(abs(cnt / draws - 1.0 / 6.0) <= 4.0 * se6 for cnt in seq_counts.values())

    g2 = torch.Generator().manual_seed(1501)
    sz_counts = Counter(int(block_randomization(2, (1, 1), (2, 4), generator=g2)["block_size"][0].item()) for _ in range(draws))
    se2 = math.sqrt(0.25 / draws)
    assert all(abs(sz_counts[sz] / draws - 0.5) <= 4.0 * se2 for sz in (2, 4))


def test_stratified_randomization_and_validation() -> None:
    strata = torch.tensor([2, 0, 2, 1, 0, 2, 1, 0, 2, 2, 1, 0, 2, 0, 1, 2, 0], dtype=torch.long)
    res = stratified_randomization(strata, ratio=(1, 1), block_sizes=(2, 4), generator=torch.Generator().manual_seed(99))
    g2, offset = torch.Generator().manual_seed(99), 0
    for label in (2, 0, 1):
        pos = torch.nonzero(strata == label, as_tuple=False).squeeze(-1)
        ref = block_randomization(int(pos.shape[0]), ratio=(1, 1), block_sizes=(2, 4), generator=g2)
        assert torch.equal(res["assignment"][pos], ref["assignment"])
        assert torch.equal(res["stratum_block_index"][pos], ref["block"])
        assert torch.equal(res["block"][pos], ref["block"] + offset)
        offset += int(ref["block"][-1].item()) + 1
        a = res["assignment"][pos]
        assert abs(int((a == 0).sum().item()) - int((a == 1).sum().item())) <= 2
    with pytest.raises(ValueError):
        block_randomization(0)
    with pytest.raises(ValueError):
        block_randomization(4, ratio=(1, 2), block_sizes=(4,))
    with pytest.raises(ValueError):
        stratified_randomization(torch.tensor([0.0, 1.0]))
