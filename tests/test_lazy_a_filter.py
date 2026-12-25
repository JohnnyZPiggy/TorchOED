"""Test scalar-threshold candidate filter in _lazy_a_scan (#2318)."""
import torch
from torchoed import approximate_design
from torchoed.solvers import frank_wolfe as fw

def test_lazy_a_scalar_filter_superset_and_accuracy(monkeypatch):
    g = torch.Generator().manual_seed(2318)
    F = torch.randn(20_000, 5, generator=g, dtype=torch.float64)
    tol = 1e-6
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 10**12)
    ref = approximate_design(F, "A", method="pairwise", tol=tol)
    monkeypatch.setattr(fw, "_LAZY_MIN_M", 0)
    orig_scan, orig_nz, checked = fw._lazy_a_scan, torch.nonzero, [0]

    def spy_scan(F_in, L, V, support, keys, R_scale, M_prev, M, state=None):
        st_keys = None if keys is None else keys.clone()
        st_P, st_n = (1.0, 0) if state is None else (state["P"], state["n"])
        captured = {}
        def spy_nz(cond, *args, **kwargs):
            out = orig_nz(cond, *args, **kwargs)
            captured["new_idx"] = out.flatten()
            return out
        monkeypatch.setattr(torch, "nonzero", spy_nz)
        try:
            res = orig_scan(F_in, L, V, support, keys, R_scale, M_prev, M, state)
        finally:
            monkeypatch.setattr(torch, "nonzero", orig_nz)
        if "new_idx" in captured and st_keys is not None and M_prev is not None:
            p = M.shape[0]
            B = torch.cholesky_inverse(L)
            e = float(torch.linalg.matrix_norm(torch.eye(p, dtype=M.dtype, device=M.device) - B @ M, ord="fro"))
            H = float(torch.linalg.matrix_norm(B, ord="fro")) / (1.0 - e)
            eps_a = fw._lazy_eps_a(M, L)
            eps_rho, rho_hat = fw._lazy_eps_rho(M, M_prev, torch.linalg.solve(M, M_prev), H)
            eta = (st_P * (1.0 + eps_rho)) / ((1.0 - eps_a) * ((1.0 - fw._F64_U) ** 2) * (1.0 - fw._gamma(st_n + 1)))
            idx0 = torch.unique(torch.cat((support, st_keys.argmax().unsqueeze(0))))
            best = (torch.linalg.solve_triangular(L.mT, F_in[idx0], upper=True, left=False) @ V).square().sum(1).max()
            old_mask = (R_scale * rho_hat) * st_keys * eta >= best / (1.0 + eps_a)
            new_mask = torch.zeros_like(old_mask); new_mask[captured["new_idx"]] = True
            assert bool((~old_mask | new_mask).all())
            checked[0] += 1
        return res

    monkeypatch.setattr(fw, "_lazy_a_scan", spy_scan)
    laz = approximate_design(F, "A", method="pairwise", tol=tol)
    assert checked[0] > 0
    assert ref["efficiency_bound"] >= 1.0 - tol and laz["efficiency_bound"] >= 1.0 - tol
    assert abs(laz["value"] - ref["value"]) <= 1.1 * tol * abs(ref["value"])
