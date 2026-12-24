import math

import torch

from torchoed.causal import graph_mass_allocation


def _quadrature_case():
    graphs = torch.tensor(
        [[[False, False], [True, False]], [[False, True], [False, False]]],
        dtype=torch.bool,
    )
    prior = torch.tensor([0.6, 0.4], dtype=torch.float64)
    weight_means = torch.zeros((2, 2, 2), dtype=torch.float64)
    weight_means[0, 1, 0] = 0.7
    weight_means[1, 0, 1] = -0.5
    weight_covs = [
        torch.tensor([[0.16]], dtype=torch.float64),
        torch.tensor([[0.1225]], dtype=torch.float64),
    ]
    sigma = torch.tensor([0.8, 0.6], dtype=torch.float64)
    return graphs, prior, weight_means, weight_covs, sigma


def test_graph_mass_allocation_quadrature_oracle() -> None:
    graphs, prior, wm, wc, sigma = _quadrature_case()
    grid = torch.linspace(-8.0, 8.0, 801, dtype=torch.float64)
    x0, x1 = torch.meshgrid(grid, grid, indexing="ij")
    s0, s1 = sigma[0], sigma[1]
    def _log_gauss(x, var):
        return -0.5 * (math.log(2.0 * math.pi) + torch.log(var) + x.square() / var)
    v0 = 0.16 * x0.square() + s1.square()
    v1 = 0.1225 * x1.square() + s0.square()
    w0 = prior[0] * torch.exp(_log_gauss(x0, s0.square()) + _log_gauss(x1 - 0.7 * x0, v0))
    w1 = prior[1] * torch.exp(_log_gauss(x1, s1.square()) + _log_gauss(x0 + 0.5 * x1, v1))
    integ = (w0.square() + w1.square()) / (w0 + w1).clamp_min(1e-300)
    u_quad = float(torch.trapezoid(torch.trapezoid(integ, grid, dim=1), grid, dim=0).item())
    res = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, [()], 1,
        draws=200_000, generator=torch.Generator().manual_seed(12345),
    )
    assert abs(res["value"] - u_quad) <= 4.0 * res["se"]


def test_graph_mass_allocation_determinism_and_feasibility() -> None:
    graphs, prior, wm, wc, sigma = _quadrature_case()
    menu = [(), (0,), (1,)]
    r1 = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 7,
        draws=200, step=2, generator=torch.Generator().manual_seed(99),
    )
    r2 = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 7,
        draws=200, step=2, generator=torch.Generator().manual_seed(99),
    )
    assert torch.equal(r1["counts"], r2["counts"])
    assert r1["value"] == r2["value"] and r1["se"] == r2["se"]
    assert int(r1["counts"].sum().item()) == 7 and bool((r1["counts"] >= 0).all())
    c0 = torch.tensor([2, 3, 2], dtype=torch.long)
    r3 = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 7,
        starts=[c0], draws=100, step=10, generator=torch.Generator().manual_seed(7),
    )
    assert r3["evaluated"] == 1
    assert torch.equal(r3["counts"], c0)


def test_graph_mass_allocation_regret_certificate_318() -> None:
    from torchoed.causal import _eb_regret_bound, _eval_u_hat, _prepare_crn, _topo_order
    graphs, prior, wm, wc, sigma = _quadrature_case()
    menu = [(), (0,), (1,)]
    c0 = (2, 2, 2)
    r_def = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 6,
        starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11),
    )
    assert set(r_def.keys()) == {"counts", "value", "se", "evaluated"}

    r_cert = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 6,
        starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11), alpha=0.05,
    )
    assert r_cert["envelope_size"] == 7
    assert torch.equal(r_cert["counts"], r_def["counts"])
    assert r_cert["value"] == r_def["value"] and r_cert["se"] == r_def["se"]

    # Hand recompute G from per-draw masses
    orders, nodes_list = [], []
    empty_pa = torch.empty(0, dtype=torch.long)
    empty_v = torch.empty(0, dtype=torch.float64)
    empty_m = torch.empty((0, 0), dtype=torch.float64)
    for a in range(2):
        _, topo = _topo_order(graphs[a])
        orders.append(topo)
        nodes, off = [], 0
        for j in range(2):
            pa = torch.nonzero(graphs[a, j], as_tuple=False).flatten()
            k = int(pa.numel())
            if k == 0:
                nodes.append((empty_pa, empty_v, empty_m, empty_m))
            else:
                mu = wm[a, j, pa]
                S = wc[a][off:off + k, off:off + k]
                evals, evecs = torch.linalg.eigh(0.5 * (S + S.T))
                nodes.append((pa, mu, S, (evecs * torch.sqrt(evals.clamp(min=0.0)).unsqueeze(0)) @ evecs.T))
                off += k
        nodes_list.append(nodes)
    crn = _prepare_crn(prior, nodes_list, 6, 2, 50, torch.Generator().manual_seed(11))
    evals = {c0}
    for i in range(3):
        if c0[i] >= 1:
            for j in range(3):
                if i != j:
                    cand = list(c0); cand[i] -= 1; cand[j] += 1
                    evals.add(tuple(cand))
    masses = {c: _eval_u_hat(c, crn, prior, nodes_list, orders, sigma, menu, "identity")[2] for c in evals}
    h = tuple(r_cert["counts"].tolist())
    L = math.log(2.0 * (7 * 6) / 0.05)
    g_hand = 0.0
    mh = masses[h].tolist()
    for a, ma_t in masses.items():
        if a == h:
            continue
        xs = [u - v for u, v in zip(ma_t.tolist(), mh)]
        xm = sum(xs) / len(xs)
        va = sum((x - xm) ** 2 for x in xs) / (len(xs) - 1)
        ba = math.sqrt(2.0 * va * L / len(xs)) + 14.0 * L / (3.0 * (len(xs) - 1))
        g_hand = max(g_hand, xm + ba)
    assert abs(r_cert["regret_bound"] - g_hand) <= 1e-12

    # Closed-form b_ab check at D=2 and D=3
    for D in (2, 3):
        m1 = torch.tensor([0.0] * (D - 1) + [1.0], dtype=torch.float64)
        m0 = torch.zeros(D, dtype=torch.float64)
        xm = 1.0 / D
        va = sum(((1.0 if i == D - 1 else 0.0) - xm) ** 2 for i in range(D)) / (D - 1)
        Lf = math.log(2.0 * 42 / 0.05)
        exp_b = xm + math.sqrt(2.0 * va * Lf / D) + 14.0 * Lf / (3.0 * (D - 1))
        assert abs(_eb_regret_bound((0,), {(0,): m0, (1,): m1}, D, 42, 0.05) - exp_b) <= 1e-12

    # Doubling rule: clear stop and cap exhaustion
    r_ok = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 6,
        starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11),
        alpha=0.05, epsilon=0.2,
    )
    assert r_ok["certified"] is True and r_ok["draws_used"] <= 50 * 64
    r_cap = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 6,
        starts=[c0], draws=20, step=1, generator=torch.Generator().manual_seed(11),
        alpha=0.05, epsilon=1e-6,
    )
    assert r_cap["certified"] is False and r_cap["draws_used"] == 20 * 64


def test_graph_mass_allocation_betting_cs_320() -> None:
    from torchoed.causal import _betting_regret_bound, _eval_u_hat, _prepare_crn, _topo_order
    # 1. §320 (e) exact check: x = (1/2, -1/2) -> Q_2 = 13/16; D=400, v=0.01 alternating path
    grid = (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9)
    L = math.log(8.0 * 42 / 0.05)
    def _math_r(xs):
        s, q = 0.0, 0.0
        for t, xv in enumerate(xs, 1):
            ht = s / t
            q += (xv - ht) ** 2
            s += xv
        D = len(xs)
        return q, s / D, min((2.0 * L + (-math.log1p(-l) - l) * (0.5 * q)) / (D * l) for l in grid)
    q2, xm2, _ = _math_r([0.5, -0.5])
    assert q2 == 13.0 / 16.0 and xm2 == 0.0
    xs_alt = [((-1.0) ** (t + 1)) * math.sqrt(0.01) for t in range(1, 401)]
    _, xm_alt, r_math = _math_r(xs_alt)
    got_alt = _betting_regret_bound((0,), {(0,): torch.zeros(400, dtype=torch.float64), (1,): torch.tensor(xs_alt, dtype=torch.float64)}, 42, 0.05)
    assert abs(got_alt - (xm_alt + r_math)) <= 1e-12
    assert abs(r_math - 0.0569) <= 5e-4

    # 2. Hand recompute of G with cs="betting" on quadrature case
    graphs, prior, wm, wc, sigma = _quadrature_case()
    menu, c0 = [(), (0,), (1,)], (2, 2, 2)
    r_def = graph_mass_allocation(graphs, prior, wm, wc, sigma, menu, 6, starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11), alpha=0.05)
    r_eb = graph_mass_allocation(graphs, prior, wm, wc, sigma, menu, 6, starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11), alpha=0.05, cs="bernstein")
    r_bet = graph_mass_allocation(graphs, prior, wm, wc, sigma, menu, 6, starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11), alpha=0.05, cs="betting")
    # 3. Default unchanged
    assert r_def.keys() == r_eb.keys() and torch.equal(r_def["counts"], r_eb["counts"])
    assert all(r_def[k] == r_eb[k] for k in r_def if k != "counts")

    orders, nodes_list = [], []
    empty_pa, empty_v, empty_m = torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float64), torch.empty((0, 0), dtype=torch.float64)
    for a in range(2):
        _, topo = _topo_order(graphs[a]); orders.append(topo); nodes, off = [], 0
        for j in range(2):
            pa = torch.nonzero(graphs[a, j], as_tuple=False).flatten(); k = int(pa.numel())
            if k == 0:
                nodes.append((empty_pa, empty_v, empty_m, empty_m))
            else:
                S = wc[a][off:off + k, off:off + k]
                evals, evecs = torch.linalg.eigh(0.5 * (S + S.T))
                nodes.append((pa, wm[a, j, pa], S, (evecs * torch.sqrt(evals.clamp(min=0.0)).unsqueeze(0)) @ evecs.T)); off += k
        nodes_list.append(nodes)
    crn = _prepare_crn(prior, nodes_list, 6, 2, 50, torch.Generator().manual_seed(11))
    ev = {c0} | {tuple(c0[m] + (-1 if m == i else (1 if m == j else 0)) for m in range(3)) for i in range(3) if c0[i] >= 1 for j in range(3) if i != j}
    masses = {c: _eval_u_hat(c, crn, prior, nodes_list, orders, sigma, menu, "identity")[2] for c in ev}
    h = tuple(r_bet["counts"].tolist()); mh = masses[h].tolist()
    g_hand = max(0.0, max(_math_r([u - v for u, v in zip(ma.tolist(), mh)])[1] + _math_r([u - v for u, v in zip(ma.tolist(), mh)])[2] for a, ma in masses.items() if a != h))
    assert abs(r_bet["regret_bound"] - g_hand) <= 1e-12

    # 4. Doubling rule: betting vs bernstein at epsilon=0.2
    r_ok_eb = graph_mass_allocation(graphs, prior, wm, wc, sigma, menu, 6, starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11), alpha=0.05, epsilon=0.2, cs="bernstein")
    r_ok_bt = graph_mass_allocation(graphs, prior, wm, wc, sigma, menu, 6, starts=[c0], draws=50, step=1, generator=torch.Generator().manual_seed(11), alpha=0.05, epsilon=0.2, cs="betting")
    assert r_ok_bt["certified"] is True and r_ok_bt["draws_used"] <= r_ok_eb["draws_used"]
    assert set(r_ok_bt.keys()) == set(r_ok_eb.keys())
