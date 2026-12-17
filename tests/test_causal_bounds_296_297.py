import math
import torch

from torchoed.causal import graph_information_bounds, graph_pair_allocation, graph_pair_information


def _diag_pair(lams: list[list[float]]) -> list[list[torch.Tensor]]:
    return [[torch.eye(len(v), dtype=torch.float64) for v in lams], [torch.diag(torch.tensor(v, dtype=torch.float64)) for v in lams]]


def test_296a_nonuniform_bounds_and_ratio_certificate() -> None:
    g = torch.Generator().manual_seed(296)
    for idx in range(8):
        T, p, n = (2 if idx < 4 else 3), (1e-3, 0.1, 0.3)[idx % 3], 3 + (idx % 4)
        covs = _diag_pair([torch.exp(6.0 * torch.rand(2, generator=g, dtype=torch.float64) - 3.0).tolist() for _ in range(T)])
        prior = torch.tensor([1.0 - p, p], dtype=torch.float64)
        cnt = torch.tensor([(n + T - 1 - j) // T for j in range(T)], dtype=torch.float64)
        b, I = graph_information_bounds(covs, prior, cnt), graph_pair_information(covs, prior, cnt)
        assert float(b["lower"].item()) - 1e-12 <= I <= float(b["upper_bhattacharyya"].item()) + 1e-12
        i_star = graph_pair_allocation(covs, prior, n, method="enumerate")["information"]
        assert float(b["ratio_certificate"].item()) <= I / i_star + 1e-12


def test_296a_grouped_k3_merged_prior() -> None:
    c1 = [torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64)), torch.diag(torch.tensor([3.0, 1.0], dtype=torch.float64))]
    c3 = [torch.diag(torch.tensor([2.5, 0.5], dtype=torch.float64)), torch.diag(torch.tensor([0.7, 2.2], dtype=torch.float64))]
    cnt = torch.tensor([2.0, 1.0], dtype=torch.float64)
    I = graph_pair_information([c1, c3], torch.tensor([0.5, 0.5], dtype=torch.float64), cnt)
    b = graph_information_bounds([c1, c1, c3], torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64), cnt)
    assert float(b["lower"].item()) - 1e-12 <= I <= float(b["upper_bhattacharyya"].item()) + 1e-12


def test_296b_uniform_reduction_and_guarantee() -> None:
    covs = [[torch.diag(torch.tensor(v, dtype=torch.float64))] for v in ([1.0, 2.0], [2.0, 1.0], [0.5, 3.0])]
    cnt = torch.tensor([2.0], dtype=torch.float64)
    b = graph_information_bounds(covs, torch.full((3,), 1.0 / 3.0, dtype=torch.float64), cnt)
    rho = torch.exp(-b["chernoff"]).clone()
    rho.fill_diagonal_(1.0)
    s = float(((1.0 - rho).sum() / 9.0).item())
    bk = lambda K: 2.0 * (K * math.log(K) - K + 1.0) / ((1.0 + K**-0.5) * (K**0.5 - 1.0) ** 2)
    assert abs(float(b["upper_bhattacharyya"].item()) - min(math.log(3.0), math.log1p(6.0 * s), bk(3.0) * s)) <= 1e-14
    b2 = graph_information_bounds(covs[:2], torch.tensor([0.5, 0.5], dtype=torch.float64), cnt)
    assert abs(float(b2["guarantee"].item()) - 1.0 / bk(2.0)) <= 1e-12
    assert abs(float(b2["guarantee"].item()) - 0.379106) <= 1e-6
    bsk = graph_information_bounds(covs[:2], torch.tensor([1.0 - 1e-5, 1e-5], dtype=torch.float64), cnt)
    assert abs(float(bsk["guarantee"].item()) - 0.0474) <= 1e-4


def test_297a_counterexample_exact_values() -> None:
    covs = _diag_pair([[1.0 / 200.0], [50.0]])
    prior = torch.tensor([249.0 / 250.0, 1.0 / 250.0], dtype=torch.float64)
    v1 = graph_pair_information(covs, prior, 13.0 * torch.tensor([7.0 / 20.0, 13.0 / 20.0], dtype=torch.float64))
    v2 = graph_pair_information(covs, prior, 13.0 * torch.tensor([3.0 / 4.0, 1.0 / 4.0], dtype=torch.float64))
    vm = graph_pair_information(covs, prior, 13.0 * torch.tensor([11.0 / 20.0, 9.0 / 20.0], dtype=torch.float64))
    assert abs(v1 - 0.0260764094579113845) <= 1e-12 and abs(v2 - 0.0260776348050887396) <= 1e-12
    assert abs(vm - 0.0260767431482640014) <= 1e-12 and abs(0.5 * (v1 + v2) - vm - 2.78983236e-7) <= 1e-12


def test_297cd_global_upper_bound_and_gap() -> None:
    g = torch.Generator().manual_seed(297)
    for idx in range(6):
        T, d, p, n = 2 + (idx % 3), 1 + (idx % 3), (1e-4, 1e-2, 0.3)[idx % 3], 3 + (idx % 6)
        lams = [torch.exp(12.0 * torch.rand(d, generator=g, dtype=torch.float64) - 6.0).tolist() for _ in range(T)]
        covs, prior = _diag_pair(lams), torch.tensor([1.0 - p, p], dtype=torch.float64)
        en, mi = graph_pair_allocation(covs, prior, n, method="enumerate"), graph_pair_allocation(covs, prior, n, method="mirror")
        assert en["global_upper_bound"] >= en["information"] - 1e-12 and mi["global_gap"] >= -1e-12
        c_max = max(sum(0.5 * math.log(0.5 * (lam + 1.0) / math.sqrt(lam)) for lam in row) for row in lams)
        assert en["global_upper_bound"] - en["information"] <= math.pi * math.sqrt(p * (1.0 - p)) * math.exp(-n * c_max) + 1e-12
