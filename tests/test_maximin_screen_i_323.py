from fractions import Fraction
import torch
from torchoed import maximin_design
from torchoed.certificates.robust import _maximin_evaluate, _maximin_screen_a, _maximin_screen_a_ev, _maximin_screen_i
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

def test_exact_check_323e():
    g = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.1, 0.0], [0.0, 0.1]], dtype=torch.float64)
    F = torch.stack([g * torch.tensor([1.0, 2.0], dtype=torch.float64), g])
    B = torch.stack([torch.diag(torch.tensor([1.0, 4.0], dtype=torch.float64)), torch.eye(2, dtype=torch.float64)])
    w, lam = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64)
    local, bounds = torch.tensor([4.0, 4.0], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)
    sens, cert = _maximin_evaluate(F, w, "I", B, lam, local, bounds)
    frac = lambda t: [[Fraction(str(v)) for v in row] for row in t.tolist()]
    s_all, t_all, r2 = [], [], range(2)
    for k in r2:
        fk, bk = frac(F[k]), frac(B[k])
        mk = [[sum(Fraction(str(w[i].item())) * fk[i][a] * fk[i][b] for i in range(4)) for b in r2] for a in r2]
        det = mk[0][0] * mk[1][1] - mk[0][1] * mk[1][0]
        inv = [[mk[1][1] / det, -mk[0][1] / det], [-mk[1][0] / det, mk[0][0] / det]]
        t_all.append(sum(bk[a][b] * inv[b][a] for a in r2 for b in r2))
        q = [[sum(inv[a][c] * bk[c][d] * inv[d][b] for c in r2 for d in r2) for b in r2] for a in r2]
        s_all.append([sum(fk[i][a] * q[a][b] * fk[i][b] for a in r2 for b in r2) for i in range(4)])
    assert torch.allclose(cert["scenario_values"], torch.tensor([float(v) for v in t_all], dtype=torch.float64))
    assert torch.allclose(sens, torch.tensor([[float(v) for v in row] for row in s_all], dtype=torch.float64))
    assert [max(Fraction(1, 4) * s_all[k][i] for k in r2) for i in range(4)] == [Fraction(1), Fraction(1), Fraction(1, 100), Fraction(1, 100)]
    assert _maximin_screen_i(sens, cert["scenario_values"], local, bounds, lam, _info(F, w), B).tolist() == [False, False, True, True]

def test_safety_against_reference_optima_i():
    specs = [
        (0, 2, 2, 1.0, False), (1, 2, 3, 1e2, False), (2, 2, 2, 1e4, False), (3, 3, 2, 1.0, True),
        (4, 3, 2, 1e2, False), (5, 3, 3, 1e4, False), (6, 2, 3, 1.0, False), (7, 3, 3, 1e2, False),
    ]
    m, screened_total = 120, 0
    for seed, K, p, cond, dup in specs:
        gen = torch.Generator().manual_seed(seed)
        F, B = torch.randn((K, m, p), dtype=torch.float64, generator=gen), _rand_B(K, p, cond, gen)
        if dup:
            F[-1], B[-1] = F[0], B[0]
        w_star = maximin_design(F, "I", B=B, method="interior", tol=1e-10)["weights"]
        local, bounds = _maximin_locals(F, "I", B, 1e-10, 100_000)
        designs = [(torch.full((m,), 1.0 / m, dtype=torch.float64), torch.full((K,), 1.0 / K, dtype=torch.float64), False)]
        for tol in (1e-3, 1e-6):
            sol = maximin_design(F, "I", B=B, method="interior", tol=tol)
            designs.append((sol["weights"], sol["lam"], True))
        for w, lam, is_sol in designs:
            sens, cert = _maximin_evaluate(F, w, "I", B, lam, local, bounds)
            scr = _maximin_screen_i(sens, cert["scenario_values"], local, bounds, lam, _info(F, w), B)
            if bool(scr.any()):
                assert float(w_star[scr].max().item()) <= 1e-7
            if is_sol:
                screened_total += int(scr.sum().item())
    assert screened_total >= 1

def test_screen_a_ev_bit_identical():
    gen = torch.Generator().manual_seed(11)
    F = torch.randn((3, 60, 2), dtype=torch.float64, generator=gen)
    w, lam = torch.full((60,), 1.0 / 60, dtype=torch.float64), torch.full((3,), 1.0 / 3, dtype=torch.float64)
    local, bounds = _maximin_locals(F, "A", None, 1e-10, 100_000)
    sens, cert = _maximin_evaluate(F, w, "A", None, lam, local, bounds)
    M = _info(F, w)
    ev = torch.linalg.eigvalsh(M)
    a1 = _maximin_screen_a(sens, cert["scenario_values"], local, bounds, lam, M)
    assert torch.equal(a1, _maximin_screen_a_ev(sens, cert["scenario_values"], local, bounds, lam, ev[:, 0], ev[:, -1]))

def test_end_to_end_exp_decay_screening_i():
    x = torch.linspace(0.0, 1.0, 10_001, dtype=torch.float64)
    eb = torch.exp(-torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)[:, None] * x[None, :])
    F = torch.stack((eb, -x[None, :] * eb), dim=-1)
    B = torch.diag(torch.tensor([1.5, 1.0], dtype=torch.float64)).expand(3, 2, 2).contiguous()
    res_f, res_t = maximin_design(F, "I", B=B, method="interior", screen=False), maximin_design(F, "I", B=B, method="interior", screen=True)
    assert res_t["reason"] == "certified" and "screened" in res_t
    assert res_t["ratio_bound_certified"] >= res_t["ratio_bound"] * (1.0 - 1e-6)
    assert abs(res_t["worst_efficiency_lower"] - res_f["worst_efficiency_lower"]) <= 1e-6
