import itertools
import math
import pytest
import torch
from torchoed import information_batch


@pytest.mark.parametrize("k,ids,det", [(2, [2, 3], 7), (3, [1, 2, 3], 28/3)])
def test_exact_batch(k, ids, det):
    phi = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., -1.]], dtype=torch.float64)
    K = (phi*phi.new_tensor([2/3, 1]))@phi.mT
    r = information_batch(K, 1., k, generator=torch.Generator().manual_seed(0))
    assert r["ids"].tolist() == ids
    assert r["gain"] == pytest.approx(math.log(det)/2, rel=1e-12)


@pytest.mark.parametrize("rank_deficient", [False, True])
def test_enumerated_gain(rank_deficient):
    gen = torch.Generator().manual_seed(0)
    X = torch.randn(6, 2, dtype=torch.float64, generator=gen) if rank_deficient else 2*torch.rand(8, 2, dtype=torch.float64, generator=gen)-1
    K = X@X.mT if rank_deficient else torch.exp(-torch.cdist(X, X).square())
    k, noise = (4, 1.) if rank_deficient else (3, .1)
    r = information_batch(K, noise, k, generator=torch.Generator().manual_seed(0))
    best = max(float(torch.linalg.slogdet(torch.eye(k, dtype=K.dtype)+K[list(ids)][:, list(ids)]/noise).logabsdet)/2
               for ids in itertools.combinations(range(len(K)), k))
    assert len(r["ids"].unique()) == k
    assert r["gain"] == pytest.approx(best, rel=1e-10)


@pytest.mark.parametrize("K,noise,k", [(torch.eye(2), 1., 1), (torch.ones(2, 3, dtype=torch.float64), 1., 1),
    (torch.tensor([[1., 0.], [1., 1.]], dtype=torch.float64), 1., 1),
    (torch.eye(2, dtype=torch.float64), 0., 1), (torch.eye(2, dtype=torch.float64), 1., 0),
    (torch.eye(2, dtype=torch.float64), 1., 3)])
def test_boundary(K, noise, k):
    with pytest.raises(ValueError):
        information_batch(K, noise, k)
