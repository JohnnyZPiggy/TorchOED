import pytest
import torch
from torchoed import distinct_d_efficiency_bound


def test_supplied_distinct_oracles_and_matched_batch():
    F = torch.tensor([[2, 0], [0, 1], [1, 1], [0, 2]], dtype=torch.float64)
    ids = torch.tensor([[0, 1], [0, 3]])
    expected = F.new_tensor([8/21, 1])
    for selected, value in zip(ids, expected):
        torch.testing.assert_close(distinct_d_efficiency_bound(F, selected), value, rtol=1e-12, atol=0)
    torch.testing.assert_close(distinct_d_efficiency_bound(F.expand(2, -1, -1), ids),
                               expected, rtol=1e-12, atol=0)
    repeated_features = F.new_tensor([[1, 0], [0, 1], [0, 1], [0, 1]])
    torch.testing.assert_close(distinct_d_efficiency_bound(repeated_features, torch.arange(4)),
                               F.new_tensor(1), rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match='duplicate ID'):
        distinct_d_efficiency_bound(F, torch.tensor([0, 0]))
