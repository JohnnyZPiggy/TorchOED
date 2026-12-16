"""Diagnose _maximin_interior stall on logistic cells (2,100,1), (2,1000,1), (2,1000,2) (#2015).

Instruments a copy of _interior_maximin (src/torchoed/solvers/interior_point.py); src/ is read-only.
"""
import json, math, os, pathlib, platform, subprocess, time
import torch
from torchoed import maximin_certificate
from torchoed.certificates.robust import _maximin_evaluate
from torchoed.information import weighted_information
from torchoed.solvers.interior_point import _max_step
from torchoed.solvers.maximin import _maximin_locals

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)
CELLS = [(2, 100, 1), (2, 1000, 1), (2, 1000, 2)]
CMD = r".venv\Scripts\python.exe reports/p3-interior-stall-diagnosis/run.py"


def make_F(K: int, m: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a, b = torch.randn(K, generator=g, dtype=torch.float64), 0.5 + torch.rand(K, generator=g, dtype=torch.float64)
    x = torch.linspace(-3, 3, m, dtype=torch.float64)
    s = torch.sigmoid(a[:, None] + b[:, None] * x)
    return (s * (1 - s)).sqrt()[:, :, None] * torch.stack((torch.ones_like(x), x), -1)


def run_inst(F, local, bounds, *, w_init=None, F_full=None, keep=None, tol=1e-6, cap=200, rec_hist=True):
    K, m, p = F.shape
    F_cert = F if F_full is None else F_full
    iu = torch.triu_indices(p, p, device=F.device)
    c = torch.where(iu[0] == iu[1], 1.0, 2.0 ** 0.5).to(dtype=F.dtype)

    def oracle(wc, lc):
        L, info = torch.linalg.cholesky_ex(weighted_information(F, wc.expand(K, -1)))
        if bool((info != 0).any()):
            return None
        v = (2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - local) / p
        Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
        V = Z[:, iu[0]] * Z[:, iu[1]] * c[None, :, None]
        Bm = (V * (lc / p).sqrt()[:, None, None]).reshape(-1, m)
        return v, Z.square().sum(1) / p, Bm.mT @ Bm

    w = torch.full((m,), 1.0 / m, dtype=F.dtype) if w_init is None else w_init.clone()
    lam = torch.full((K,), 1.0 / K, dtype=F.dtype)
    v0 = oracle(w, lam)[0]
    t, z, nu, s = v0.min() - 0.1, torch.ones_like(w), w.new_tensor(1.0), v0 - (v0.min() - 0.1)
    best, best_sc, hist, reason = None, -float("inf"), [], "max_iter"
    for it in range(cap + 1):
        out = oracle(w, lam)
        if out is None:
            reason = "numerical"; break
        v, g, H = out
        wn, ln = w.clamp(min=0.0), lam.clamp(min=0.0)
        wn, ln = wn / wn.sum(), ln / ln.sum()
        wf = wn if keep is None else torch.zeros(F_cert.shape[1], dtype=F.dtype).scatter_(0, keep, wn)
        cert = _maximin_evaluate(F_cert, wf, "D", None, ln, local, bounds)[1]
        sc_val, done = float(cert["ratio_bound"]), float(cert["ratio_bound"]) >= 1.0 - tol
        if best is None or sc_val > best_sc:
            best, best_sc = (wf.clone(), ln.clone(), sc_val, float(cert["worst_efficiency_lower"]), it), sc_val
        mu, D1, rp, rd = float((lam @ s + w @ z) / (K + m)), lam / s, v - t - s, -(lam @ g) - z + nu
        A = w.new_zeros((m + 2, m + 2))
        A[:m, :m] = H + (g * D1[:, None]).mT @ g
        A[:m, :m].diagonal().add_(z / w)
        A[:m, m] = A[m, :m] = -(D1 @ g); A[m, m] = D1.sum(); A[:m, m + 1] = A[m + 1, :m] = 1.0
        sc = torch.cat([w.sqrt(), w.new_ones(2)])
        A_sc = A * sc[:, None] * sc[None, :]
        rec = dict(it=it, ratio_bound=sc_val)
        if rec_hist:
            amax = float(A_sc.abs().max())
            cv = float(torch.linalg.cond(A_sc)) if math.isfinite(amax) and amax < 1e140 else float("inf")
            rec.update(worst_eff=float(cert["worst_efficiency_lower"]), rp_norm=float(rp.norm()), rd_norm=float(rd.norm()),
                       mu=mu, comp_lam_s=float(lam @ s), comp_w_z=float(w @ z), w_min=float(w.min()),
                       n_w_lt_1e12=int((w < 1e-12).sum()), cond=cv if math.isfinite(cv) else None,
                       lam_min=float(lam.min()), lam_max=float(lam.max()))
            if it % 10 == 0 or done or it == cap:
                rec["cert_ratio"] = float(cert["ratio_bound"])
        if done or it == cap:
            hist.append(rec); reason = "certified" if done else "max_iter"; break
        LU, piv, lu_info = torch.linalg.lu_factor_ex(A_sc)
        if int(lu_info) != 0 or not bool(torch.isfinite(LU).all()):
            hist.append(rec); reason = "numerical"; break
        def step(mu_, cs, cw):
            a, b = (mu_ - lam * s - cs - lam * rp) / s, (mu_ - w * z - cw) / w
            rhs = torch.cat([-rd + a @ g + b, (1.0 - lam.sum() - a.sum()).unsqueeze(0), (1.0 - w.sum()).unsqueeze(0)])
            x = sc * torch.linalg.lu_solve(LU, piv, (sc * rhs).unsqueeze(-1)).squeeze(-1)
            dw, dt, dnu = x[:m], x[m], x[m + 1]; ds = g @ dw - dt + rp
            return dw, dt, dnu, ds, a + lam * rp / s - lam * ds / s, b - z * dw / w
        dw, dt, dnu, ds, dlam, dz = step(0.0, 0.0, 0.0)
        if not all(bool(torch.isfinite(u).all()) for u in (dw, dt, dnu, ds, dlam, dz)):
            hist.append(rec); reason = "numerical"; break
        ap0, ad0 = min(1.0, _max_step(w, dw), _max_step(s, ds)), min(1.0, _max_step(lam, dlam), _max_step(z, dz))
        sig = float((((lam + ad0 * dlam) @ (s + ap0 * ds) + (w + ap0 * dw) @ (z + ad0 * dz)) / (K + m) / mu) ** 3)
        dw, dt, dnu, ds, dlam, dz = step(sig * mu, dlam * ds, dw * dz)
        if not all(bool(torch.isfinite(u).all()) for u in (dw, dt, dnu, ds, dlam, dz)):
            hist.append(rec); reason = "numerical"; break
        ap, ad = min(1.0, 0.99 * min(_max_step(w, dw), _max_step(s, ds))), min(1.0, 0.99 * min(_max_step(lam, dlam), _max_step(z, dz)))
        rec.update(ap=ap, ad=ad, sigma=sig); hist.append(rec)
        w, s, t = (w + ap * dw) / (w + ap * dw).sum(), s + ap * ds, t + ap * dt
        lam, z, nu = lam + ad * dlam, z + ad * dz, nu + ad * dnu
    return dict(reason=reason, iterations=hist[-1]["it"], best_ratio=best[2], best_eff=best[3],
                local_bounds=[float(x) for x in bounds], w_final=best[0], lam_final=best[1], history=hist)


root = pathlib.Path(__file__).resolve().parent
sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
t0, cells_out = time.perf_counter(), []
for K, m, seed in CELLS:
    F = make_F(K, m, seed)
    loc9, bnd9 = _maximin_locals(F, "D", None, 1e-9, 100_000)
    base = run_inst(F, loc9, bnd9, rec_hist=True)
    mc = maximin_certificate(F, base["w_final"], "D", lam=base["lam_final"])
    loc12, bnd12 = _maximin_locals(F, "D", None, 1e-12, 100_000)
    var_a = run_inst(F, loc12, bnd12, rec_hist=False)
    keep = torch.nonzero(base["w_final"] >= 1e-10).flatten()
    w_r = base["w_final"][keep]; w_r = w_r / w_r.sum()
    var_b = run_inst(F[:, keep], loc9, bnd9, w_init=w_r, F_full=F, keep=keep, rec_hist=False)
    cells_out.append(dict(
        K=K, m=m, seed=seed, final_cert_ratio=float(mc["ratio_bound"]),
        base={k: v for k, v in base.items() if k not in ("w_final", "lam_final")},
        var_a_local_1e12=dict(reason=var_a["reason"], iterations=var_a["iterations"],
                              best_ratio=var_a["best_ratio"], local_bounds=var_a["local_bounds"]),
        var_b_rounded_restart=dict(support=int(keep.numel()), reason=var_b["reason"],
                                   iterations=var_b["iterations"], best_ratio=var_b["best_ratio"]),
    ))
    print(f"({K},{m},{seed}) bnd9={base['local_bounds']} base={base['reason']}/{base['best_ratio']:.8f}@{base['iterations']} "
          f"cert={float(mc['ratio_bound']):.8f} var_a={var_a['reason']}/{var_a['best_ratio']:.8f}@{var_a['iterations']} "
          f"var_b(|S|={keep.numel()})={var_b['reason']}/{var_b['best_ratio']:.8f}@{var_b['iterations']}", flush=True)
out = dict(library_sha=sha, cpu="AMD Ryzen 7 4800H", processor=platform.processor(),
           python=platform.python_version(), torch=torch.__version__, threads=1,
           wall_seconds=time.perf_counter() - t0, command=CMD, cells=cells_out)
(root / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
