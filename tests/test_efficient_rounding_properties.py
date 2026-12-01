import torch

from torchoed import efficient_rounding


def test_uniform_three_point_counts_and_exact_multiples():
    w = torch.full((3,), 1 / 3, dtype=torch.float64)
    for n in (3, 4, 5, 6, 7, 30):
        counts = efficient_rounding(w, n)["counts"]
        assert int(counts.sum()) == n
        if n == 6:
            assert counts.tolist() == [2, 2, 2]
        elif n == 30:
            assert counts.tolist() == [10, 10, 10]


def test_uniform_three_point_n5_tie_break_bounds():
    w = torch.full((3,), 1 / 3, dtype=torch.float64)
    counts = efficient_rounding(w, 5)["counts"]
    assert int(counts.sum()) == 5
    assert all(c in (1, 2) for c in counts.tolist())


def test_pukelsheim_rieder_bound_dirichlet_weights():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        k = int(torch.randint(4, 9, (1,), generator=g).item())
        raw = torch.empty(k, dtype=torch.float64).exponential_(generator=g)
        w = raw / raw.sum()
        support_size = int((w > 0).sum().item())
        bound = 1.0 + support_size / 2.0
        for n in (10, 50):
            counts = efficient_rounding(w, n)["counts"]
            assert int(counts.sum()) == n
            assert bool(((counts.to(torch.float64) - n * w).abs() <= bound).all())


def test_zero_weights_receive_zero_runs():
    w = torch.tensor([0.0, 0.25, 0.0, 0.5, 0.0, 0.25, 0.0], dtype=torch.float64)
    for n in (3, 4, 7, 12):
        result = efficient_rounding(w, n)
        counts = result["counts"]
        assert int(counts.sum()) == n
        assert bool((counts[w == 0] == 0).all())
        assert set(result["ids"].tolist()).issubset({1, 3, 5})
