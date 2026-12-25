import torch

from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_evaluate, _maximin_screen_a, _maximin_screen_i
from torchoed.solvers.maximin import _maximin_locals


def _info(F: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    s = w > 0
    return torch.einsum("kmi,m,kmj->kij", F[:, s], w[s], F[:, s])


def _rand_B(K: int, p: int, cond: float, gen: torch.Generator) -> torch.Tensor:
    out = []
    for _ in range(K):
        Q, _ = torch.linalg.qr(torch.randn((p, p), dtype=torch.float64, generator=gen))
        ev = torch.logspace(0.0, torch.log10(torch.tensor(cond, dtype=torch.float64)).item(), p, dtype=torch.float64)
        out.append((Q * ev) @ Q.T)
    return torch.stack(out)


def test_safety_against_reference_optima_a_327():
    specs = [(0, 2, 2, False), (1, 2, 3, False), (2, 3, 2, False), (3, 3, 3, True), (4, 5, 2, False), (5, 5, 3, False)]
    m = 300
    for seed, K, p, dup in specs:
        gen = torch.Generator().manual_seed(seed)
        F = torch.randn((K, m, p), dtype=torch.float64, generator=gen)
        if dup:
            F[-1] = F[0]
        w_star = maximin_design(F, "A", method="interior", tol=1e-10)["weights"]
        local, bounds = _maximin_locals(F, "A", None, 1e-10, 100_000)
        designs = [(torch.full((m,), 1.0 / m, dtype=torch.float64), torch.full((K,), 1.0 / K, dtype=torch.float64))]
        for tol in (1e-3, 1e-6):
            sol = maximin_design(F, "A", method="interior", tol=tol)
            designs.append((sol["weights"], sol["lam"]))
        for w, lam in designs:
            sens, cert = _maximin_evaluate(F, w, "A", None, lam, local, bounds)
            scr = _maximin_screen_a(sens, cert["scenario_values"], local, bounds, lam, _info(F, w))
            if bool(scr.any()):
                assert float(w_star[scr].max().item()) <= 1e-7


def test_safety_against_reference_optima_i_327():
    specs = [
        (0, 2, 2, 1.0, False), (1, 2, 3, 1e2, False), (2, 2, 2, 1e4, False), (3, 3, 2, 1.0, True),
        (4, 3, 2, 1e2, False), (5, 3, 3, 1e4, False), (6, 2, 3, 1.0, False), (7, 3, 3, 1e2, False),
    ]
    m = 120
    for seed, K, p, cond, dup in specs:
        gen = torch.Generator().manual_seed(seed)
        F, B = torch.randn((K, m, p), dtype=torch.float64, generator=gen), _rand_B(K, p, cond, gen)
        if dup:
            F[-1], B[-1] = F[0], B[0]
        w_star = maximin_design(F, "I", B=B, method="interior", tol=1e-10)["weights"]
        local, bounds = _maximin_locals(F, "I", B, 1e-10, 100_000)
        designs = [(torch.full((m,), 1.0 / m, dtype=torch.float64), torch.full((K,), 1.0 / K, dtype=torch.float64))]
        for tol in (1e-3, 1e-6):
            sol = maximin_design(F, "I", B=B, method="interior", tol=tol)
            designs.append((sol["weights"], sol["lam"]))
        for w, lam in designs:
            sens, cert = _maximin_evaluate(F, w, "I", B, lam, local, bounds)
            scr = _maximin_screen_i(sens, cert["scenario_values"], local, bounds, lam, _info(F, w), B)
            if bool(scr.any()):
                assert float(w_star[scr].max().item()) <= 1e-7


def test_strict_gain_over_main_327():
    # Measured on main (pre-§327, commit 77f83dd) for I seed=4, K=3, p=2, cond=1e2, tol=1e-4: screened=14.
    gen = torch.Generator().manual_seed(4)
    F, B = torch.randn((3, 120, 2), dtype=torch.float64, generator=gen), _rand_B(3, 2, 1e2, gen)
    w_star = maximin_design(F, "I", B=B, method="interior", tol=1e-10)["weights"]
    local, bounds = _maximin_locals(F, "I", B, 1e-10, 100_000)
    sol = maximin_design(F, "I", B=B, method="interior", tol=1e-4)
    sens, cert = _maximin_evaluate(F, sol["weights"], "I", B, sol["lam"], local, bounds)
    scr = _maximin_screen_i(sens, cert["scenario_values"], local, bounds, sol["lam"], _info(F, sol["weights"]), B)
    assert int(scr.sum().item()) > 14
    assert float(w_star[scr].max().item()) <= 1e-7
