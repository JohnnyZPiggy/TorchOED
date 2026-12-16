"""Tests for active-set interior-point maximin solver (m > 2 000, #1924)."""
import ctypes
import sys
import torch
from torchoed import maximin_certificate, maximin_design
from torchoed.solvers.maximin import _maximin_interior, _maximin_locals


def _exp_decay_F(m: int, K: int = 60) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)[:, None]
    e = torch.exp(-b * x[None, :])
    return torch.stack((e, -x[None, :] * e), dim=-1)


def _rss_bytes() -> int:
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("pf", ctypes.c_ulong), ("PeakWS", ctypes.c_size_t),
                        ("WS", ctypes.c_size_t), ("qpp", ctypes.c_size_t), ("pp", ctypes.c_size_t),
                        ("qnp", ctypes.c_size_t), ("np", ctypes.c_size_t), ("pfu", ctypes.c_size_t), ("ppfu", ctypes.c_size_t)]
        pmc = PMC(cb=ctypes.sizeof(PMC))
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return int(pmc.PeakWS)
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def test_exp_decay_10k_and_100k_with_memory_guard():
    F10 = _exp_decay_F(10_001)
    r10 = maximin_design(F10, "D", method="interior", tol=1e-6)
    assert r10["reason"] == "certified" and r10["ratio_bound"] >= 1.0 - 1e-6
    assert abs(r10["worst_efficiency_lower"] - 0.78754133) < 1e-6
    cert = maximin_certificate(F10, r10["weights"], "D", lam=r10["lam"])
    assert abs(cert["ratio_bound"] - r10["ratio_bound"]) < 1e-9

    F100 = _exp_decay_F(100_001)
    rss0 = _rss_bytes()
    r100 = maximin_design(F100, "D", method="interior", tol=1e-6)
    rss_growth = _rss_bytes() - rss0
    assert r100["reason"] == "certified" and r100["ratio_bound"] >= 1.0 - 1e-6
    assert abs(r100["worst_efficiency_lower"] - 0.78754133) < 1e-6
    assert rss_growth < 1 << 30


def test_active_set_matches_direct_full_search_d_and_a():
    F = _exp_decay_F(2_500, K=4)
    for crit in ("D", "A"):
        r_act = maximin_design(F, crit, method="interior", tol=1e-6)
        local, bounds = _maximin_locals(F, crit, None, 1e-9, 100_000)
        r_full = _maximin_interior(F, crit, None, local, bounds, 1e-6, 10_000)
        assert r_act["reason"] == "certified" and r_full["reason"] == "certified"
        assert abs(r_act["worst_efficiency_lower"] - r_full["worst_efficiency_lower"]) < 2e-6


def test_random_candidates_d_i_and_k200_m4000():
    gen = torch.Generator().manual_seed(0)
    F = torch.randn(4, 5_000, 3, generator=gen, dtype=torch.float64)
    A = torch.randn(4, 3, 3, generator=gen, dtype=torch.float64)
    B = A.mT @ A + torch.eye(3, dtype=torch.float64)
    for crit, b_arg in (("D", None), ("I", B)):
        r = maximin_design(F, crit, B=b_arg, method="interior", tol=1e-6)
        assert r["reason"] == "certified" and r["ratio_bound"] >= 1.0 - 1e-6
    r200 = maximin_design(torch.randn(200, 4_000, 2, generator=gen, dtype=torch.float64), "D", method="interior", tol=1e-6)
    assert r200["reason"] == "certified" and r200["ratio_bound"] >= 1.0 - 1e-6
