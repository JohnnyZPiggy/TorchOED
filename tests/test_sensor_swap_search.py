import pytest
import torch

import torchoed as t


def _dense_psi(U: torch.Tensor, w: torch.Tensor, sigma: float) -> float:
    A = torch.eye(U.shape[0], dtype=torch.float64) + (U * w) @ U.T / (sigma ** 2)
    return float(torch.linalg.slogdet(A).logabsdet.item())


def _make_instance():
    g = torch.Generator().manual_seed(2637)
    U = torch.randn((30, 40), generator=g, dtype=torch.float64)
    w0 = torch.zeros(40, dtype=torch.float64)
    w0[:8] = 1.0
    return U, w0, 0.7


def _make_proposer(r: int, seed: int = 26370):
    def propose(w: torch.Tensor, step: int):
        g = torch.Generator().manual_seed(seed + step)
        sel = torch.nonzero(w > 0.5, as_tuple=False).squeeze(1)
        unsel = torch.nonzero(w < 0.5, as_tuple=False).squeeze(1)
        rem_rows, add_rows = [], []
        for _ in range(12):
            rem_rows.append(sel[torch.randperm(sel.numel(), generator=g)[:r]])
            add_rows.append(unsel[torch.randperm(unsel.numel(), generator=g)[:r]])
        return torch.stack(rem_rows), torch.stack(add_rows)
    return propose


@pytest.mark.parametrize("r", [1, 2])
def test_telescoping_and_soundness(r: int):
    U, w0, sigma = _make_instance()
    res = t.sensor_swap_search(U, w0, _make_proposer(r), max_steps=6, sigma=sigma, cg_tol=1e-10)
    assert float(res["weights"].sum().item()) == float(w0.sum().item())
    assert _dense_psi(U, res["weights"], sigma) - _dense_psi(U, w0, sigma) >= res["gain_lower"] - 1e-9
    w = w0.clone()
    for step_idx, (rj, aj) in enumerate(res["accepted"]):
        psi_before = _dense_psi(U, w, sigma)
        w[rj] = 0.0
        w[aj] = 1.0
        assert float(w.sum().item()) == float(w0.sum().item())
        true_gain = _dense_psi(U, w, sigma) - psi_before
        assert float(res["lower_gains"][step_idx].item()) <= true_gain + 1e-9
    assert torch.equal(w, res["weights"])


@pytest.mark.parametrize("r", [1, 2])
def test_agreement_with_dense_greedy(r: int):
    U, w0, sigma = _make_instance()
    propose = _make_proposer(r)
    g = torch.Generator().manual_seed(99)
    res = t.sensor_swap_search(
        U, w0, propose, max_steps=6, sigma=sigma, cg_tol=1e-12, precond_rank=U.shape[0], generator=g,
    )
    w = w0.clone()
    dense_accepted = []
    for step in range(6):
        rem, add = propose(w.clone(), step)
        psi_cur = _dense_psi(U, w, sigma)
        gains = []
        for j in range(rem.shape[0]):
            w_try = w.clone()
            w_try[rem[j]] = 0.0
            w_try[add[j]] = 1.0
            gains.append(_dense_psi(U, w_try, sigma) - psi_cur)
        best_j = max(range(len(gains)), key=lambda idx: gains[idx])
        if gains[best_j] > 0.0:
            w[rem[best_j]] = 0.0
            w[add[best_j]] = 1.0
            dense_accepted.append((rem[best_j].to(torch.int64), add[best_j].to(torch.int64)))
        else:
            break
    assert len(res["accepted"]) == len(dense_accepted)
    for (r1, a1), (r2, a2) in zip(res["accepted"], dense_accepted):
        assert torch.equal(r1, r2) and torch.equal(a1, a2)


def test_stop_reason_no_improving_candidate():
    U = torch.tensor([[3.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    w0 = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    res = t.sensor_swap_search(
        U, w0, lambda w, step: (torch.tensor([[0]]), torch.tensor([[2]])), max_steps=4, sigma=1.0,
    )
    assert res["stop_reason"] == "no_improving_candidate"
    assert res["steps"] == 1
    assert torch.equal(res["weights"], w0)
    assert res["gain_lower"] == 0.0


def test_validation_errors():
    U = torch.eye(3, dtype=torch.float64)
    w0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    prop = lambda w, step: (torch.tensor([[0]]), torch.tensor([[1]]))
    with pytest.raises(ValueError):
        t.sensor_swap_search(U, w0, prop, max_steps=0)
    with pytest.raises(ValueError):
        t.sensor_swap_search(U, torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64), prop, max_steps=1)
    # A1 scalar witness: n=1, m=3, U=(1,1,1), sigma=1, w=(1,0,0), remove=[[0]], add=[[1,2]]
    U1 = torch.ones((1, 3), dtype=torch.float64)
    with pytest.raises(ValueError):
        t.sensor_swap_search(
            U1, w0, lambda w, step: (torch.tensor([[0]]), torch.tensor([[1, 2]])), max_steps=2, sigma=1.0,
        )
