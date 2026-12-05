import math

import pytest
import torch

from torchoed import choice_design, choice_error, maxdiff_information, mnl_information


def test_maxdiff_hand_oracles():
    X = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]], dtype=torch.float64)
    b0 = torch.zeros(2, dtype=torch.float64)
    torch.testing.assert_close(mnl_information(X, b0), torch.tensor([[2 / 3, 1 / 3], [1 / 3, 2 / 3]], dtype=torch.float64), atol=1e-15, rtol=0)
    torch.testing.assert_close(maxdiff_information(X, b0, "sequential"), torch.tensor([[7 / 6, 7 / 12], [7 / 12, 7 / 6]], dtype=torch.float64), atol=1e-15, rtol=0)
    torch.testing.assert_close(maxdiff_information(X, b0, "paired"), torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64), atol=1e-15, rtol=0)

    b1, a = torch.tensor([0.5, -0.5], dtype=torch.float64), [math.sqrt(math.e), 1.0 / math.sqrt(math.e), 1.0]
    Z, rows = sum(a), X[0]
    D = [[torch.outer(rows[i] - rows[j], rows[i] - rows[j]) for j in range(3)] for i in range(3)]
    H1 = sum(a[i] * a[j] * D[i][j] for i in range(3) for j in range(i + 1, 3)) / (Z ** 2)
    H_seq = H1 + sum((a[b] / Z) * a[i] * a[j] * D[i][j] / ((a[i] + a[j]) ** 2) for b, (i, j) in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))))
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    R = sum(a[i] / a[j] for i, j in pairs)
    v = sum((a[i] / a[j]) * (rows[i] - rows[j]) for i, j in pairs)
    H_pair = sum((a[i] / a[j]) * D[i][j] for i, j in pairs) / R - torch.outer(v, v) / (R ** 2)

    got_seq, got_pair = maxdiff_information(X, b1, "sequential"), maxdiff_information(X, b1, "paired")
    for got, ref, printed in (
        (got_seq, H_seq, [[1.12853217825420, 0.596508535224317], [0.596508535224317, 1.05919376110451]]),
        (got_pair, H_pair, [[1.69117939849708, 0.980686087891214], [0.980686087891214, 1.69117939849708]]),
    ):
        torch.testing.assert_close(got, ref, atol=1e-14, rtol=0)
        torch.testing.assert_close(got, torch.tensor(printed, dtype=torch.float64), atol=1e-13, rtol=0)


def _random_case():
    g = torch.Generator().manual_seed(0)
    return torch.randn(2, 4, 3, generator=g, dtype=torch.float64), torch.randn(2, 3, generator=g, dtype=torch.float64)


@pytest.mark.parametrize("model", ["sequential", "paired"])
def test_maxdiff_enumeration_oracle(model):
    X, beta = _random_case()
    got = maxdiff_information(X, beta, model)
    assert got.shape == (2, 3, 3)
    for r in range(2):
        ref = torch.zeros(3, 3, dtype=torch.float64)
        br = beta[r].detach().clone().requires_grad_(True)
        for s in range(2):
            u = X[s] @ br
            lse = torch.logsumexp(torch.stack([u[i] - u[j] for i in range(4) for j in range(4) if i != j]), 0)
            for b in range(4):
                nb = [j for j in range(4) if j != b]
                for idx_w, w in enumerate(nb):
                    logp = (torch.log_softmax(u, 0)[b] + torch.log_softmax(-u[nb], 0)[idx_w]) if model == "sequential" else ((u[b] - u[w]) - lse)
                    score = torch.autograd.grad(logp, br, retain_graph=True)[0]
                    ref = ref + logp.detach().exp() * torch.outer(score, score)
        torch.testing.assert_close(got[r], ref, atol=1e-12, rtol=0)


def test_maxdiff_sequential_dominates_mnl():
    X, beta = _random_case()
    for r in range(2):
        assert torch.linalg.eigvalsh(maxdiff_information(X, beta[r], "sequential") - mnl_information(X, beta[r])).min().item() >= -1e-12


def test_choice_error_and_design_maxdiff():
    X, beta = _random_case()
    M = maxdiff_information(X, beta, "paired")
    ref = torch.exp(-torch.linalg.slogdet(M).logabsdet / 3).mean().item()
    assert abs(choice_error(X, beta, "D", model="paired") - ref) <= 1e-12 * ref
    assert choice_error(X, beta, "D") == choice_error(X, beta, "D", model="mnl")

    cands = torch.randn(6, 2, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    b = torch.tensor([0.3, -0.4], dtype=torch.float64)
    res = choice_design(cands, 2, 3, b, model="sequential", restarts=2, max_iter=20, generator=torch.Generator().manual_seed(0))
    assert abs(res["error"] - choice_error(res["X"], b, model="sequential")) <= 1e-14 * res["error"]
    ids = res["ids"]
    for s in range(2):
        for j in range(3):
            for c in set(range(6)) - set(ids[s].tolist()):
                trial = ids.clone(); trial[s, j] = c
                assert choice_error(cands[trial], b, model="sequential") >= res["error"] * (1.0 - 1e-12)


def test_maxdiff_invalid_arguments():
    X, b, cands = torch.randn(1, 3, 2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64), torch.randn(4, 2, dtype=torch.float64)
    for fn in (lambda: maxdiff_information(X, b, model="best"), lambda: choice_error(X, b, model="best"), lambda: choice_design(cands, 2, 3, b, model="best"),
               lambda: maxdiff_information(X[:, :2], b), lambda: choice_design(cands, 2, 2, b, model="paired")):
        with pytest.raises(ValueError):
            fn()
