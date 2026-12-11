"""P8 exit experiment (#1520): 10^6-parameter sensor placement with certified D/A bounds.

Frozen problem specification (Issue #1520):
  - Unit square interior grid N x N, h = 1 / (N + 1), n = N^2.
  - A = -Delta_h + kappa^2 I (5-point Dirichlet Laplacian), kappa = 10.
  - Prior Gamma = A^{-2} (Gamma^{1/2} = A^{-1}), diagonalized by orthonormal 2-D DST-I.
  - m = 200 candidate point sensors at 1-based (floor((a + 0.5)*N/20) + 1, floor((b + 0.5)*N/10) + 1),
    a = 0..19, b = 0..9; k = 20; sigma^2 = 0.1 * mean(diag(K)).
  - Runs N = 40 (with independent dense checks) and N = 1000 (n = 10^6).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import torch

from torchoed.certificates.sensor import sensor_a_certificate
from torchoed.solvers.sensor import (
    sensor_a_placement,
    sensor_gap_bound,
    sensor_logdet_bounds,
    sensor_placement,
    sensor_round,
)

KAPPA = 10.0
M_X, M_Y = 20, 10
M = M_X * M_Y
K_SENSORS = 20


def _peak_rss_mb() -> float:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return usage / (1024.0 * 1024.0)
        return usage / 1024.0
    except Exception:
        return float("nan")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _gpu_peak_mb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return None


def _reset_gpu_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _dst1_1d_last(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 1-D DST-I along the last dimension via torch.fft.rfft (length 2*(N+1))."""
    n = x.shape[-1]
    ext = x.new_zeros((*x.shape[:-1], 2 * (n + 1)))
    ext[..., 1 : n + 1] = x
    ext[..., n + 2 :] = -torch.flip(x, dims=(-1,))
    spec = torch.fft.rfft(ext, dim=-1)
    scale = math.sqrt(2.0 / (n + 1)) * (-0.5)
    return spec[..., 1 : n + 1].imag * scale


def _dst1_2d(grid: torch.Tensor) -> torch.Tensor:
    """Orthonormal 2-D DST-I on (..., N, N)."""
    y = _dst1_1d_last(grid)
    y = _dst1_1d_last(y.transpose(-1, -2)).transpose(-1, -2)
    return y


def _laplacian_eigs_2d(n_grid: int, kappa: float, device: torch.device) -> torch.Tensor:
    h = 1.0 / (n_grid + 1)
    idx = torch.arange(1, n_grid + 1, dtype=torch.float64, device=device)
    s = (4.0 / (h * h)) * torch.sin(0.5 * math.pi * h * idx).square()
    return s[:, None] + s[None, :] + kappa * kappa


def _make_spectral_op(lam: torch.Tensor, power: int, chunk: int = 8):
    n_grid = lam.shape[0]
    mult = lam.pow(power)

    def apply(v: torch.Tensor) -> torch.Tensor:
        is_1d = v.ndim == 1
        mat = v[:, None] if is_1d else v
        cols = mat.shape[1]
        out = torch.empty_like(mat)
        for start in range(0, cols, chunk):
            end = min(start + chunk, cols)
            block = mat[:, start:end].T.reshape(end - start, n_grid, n_grid)
            y = _dst1_2d(_dst1_2d(block) * mult)
            out[:, start:end] = y.reshape(end - start, n_grid * n_grid).T
        return out[:, 0] if is_1d else out

    return apply


def _sensor_indices(n_grid: int) -> list[tuple[int, int]]:
    nodes: list[tuple[int, int]] = []
    for a in range(M_X):
        ia = int(math.floor((a + 0.5) * n_grid / M_X))  # 0-based (1-based is +1)
        for b in range(M_Y):
            jb = int(math.floor((b + 0.5) * n_grid / M_Y))
            nodes.append((ia, jb))
    return nodes


def _build_dense_laplacian(n_grid: int, kappa: float, device: torch.device) -> torch.Tensor:
    h = 1.0 / (n_grid + 1)
    eye = torch.eye(n_grid, dtype=torch.float64, device=device)
    d1 = 2.0 * eye
    idx = torch.arange(n_grid - 1, device=device)
    d1[idx, idx + 1] = -1.0
    d1[idx + 1, idx] = -1.0
    d1 = d1 / (h * h)
    return torch.kron(d1, eye) + torch.kron(eye, d1) + (kappa * kappa) * torch.eye(
        n_grid * n_grid, dtype=torch.float64, device=device
    )


def _check_dst_vs_dense(n_grid: int, apply_inv, apply_inv2, device: torch.device) -> dict:
    a_dense = _build_dense_laplacian(n_grid, KAPPA, device)
    gen = torch.Generator(device=device).manual_seed(0)
    rhs = torch.randn((n_grid * n_grid, 5), generator=gen, dtype=torch.float64, device=device)
    x1_ref = torch.linalg.solve(a_dense, rhs)
    x2_ref = torch.linalg.solve(a_dense, x1_ref)
    x1_dst = apply_inv(rhs)
    x2_dst = apply_inv2(rhs)
    rel1 = float(torch.linalg.norm(x1_dst - x1_ref) / torch.linalg.norm(x1_ref))
    rel2 = float(torch.linalg.norm(x2_dst - x2_ref) / torch.linalg.norm(x2_ref))
    passed = rel1 <= 1e-12 and rel2 <= 1e-12
    if not passed:
        raise RuntimeError(f"DST-I dense check failed: rel1={rel1}, rel2={rel2}")
    return {"rel_err_A_inv": rel1, "rel_err_A_inv2": rel2, "pass": passed}


def _run_dense_checks(
    n_grid: int,
    nodes: list[tuple[int, int]],
    sigma: float,
    d_res: dict,
    d_logdet: dict,
    d_gap: dict,
    d_round: dict,
    a_res: dict,
    a_cert: dict,
    device: torch.device,
) -> dict:
    n = n_grid * n_grid
    t = 1.0 / (sigma * sigma)
    a_dense = _build_dense_laplacian(n_grid, KAPPA, device)
    a_inv = torch.linalg.inv(a_dense)
    a2 = a_dense @ a_dense
    g_mat = torch.zeros((M, n), dtype=torch.float64, device=device)
    for idx, (ia, jb) in enumerate(nodes):
        g_mat[idx, ia * n_grid + jb] = 1.0
    u_dense = a_inv @ g_mat.T  # n x m
    eye_n = torch.eye(n, dtype=torch.float64, device=device)

    def exact_psi(w: torch.Tensor) -> float:
        h_mat = eye_n + t * (u_dense * w[None, :]) @ u_dense.T
        return float(torch.linalg.slogdet(h_mat).logabsdet)

    def exact_phi(w: torch.Tensor) -> float:
        prec = a2 + t * (g_mat.T * w[None, :]) @ g_mat
        return float(torch.trace(torch.linalg.inv(prec)))

    w_d = d_res["weights"]
    w_a = a_res["weights"]
    s_d = torch.zeros(M, dtype=torch.float64, device=device)
    s_d[d_round["subset"]] = 1.0
    s_a = torch.zeros(M, dtype=torch.float64, device=device)
    s_a[a_res["subset"]] = 1.0

    psi_wd = exact_psi(w_d)
    phi_wa = exact_phi(w_a)
    psi_sd = exact_psi(s_d)
    phi_sa = exact_phi(s_a)

    # Check 2000 seeded random subsets + greedy subsets via exact small-side dense evaluation
    k_dense = u_dense.T @ u_dense
    k2_dense = u_dense.T @ (a_inv @ (a_inv @ u_dense))
    tr_gamma = float(torch.trace(a_inv @ a_inv))
    eye_k = torch.eye(K_SENSORS, dtype=torch.float64, device=device)

    def subset_psi_exact(sub: torch.Tensor) -> float:
        return float(torch.linalg.slogdet(eye_k + t * k_dense[sub][:, sub]).logabsdet)

    def subset_phi_exact(sub: torch.Tensor) -> float:
        chol = torch.linalg.cholesky(eye_k + t * k_dense[sub][:, sub])
        return tr_gamma - t * float(torch.diagonal(torch.cholesky_solve(k2_dense[sub][:, sub], chol)).sum())

    gen = torch.Generator(device="cpu").manual_seed(0)
    max_rand_psi = float("-inf")
    min_rand_phi = float("inf")
    for _ in range(2000):
        sub = torch.randperm(M, generator=gen)[:K_SENSORS].to(device=device)
        p_val = subset_psi_exact(sub)
        a_val = subset_phi_exact(sub)
        if p_val > max_rand_psi:
            max_rand_psi = p_val
        if a_val < min_rand_phi:
            min_rand_phi = a_val

    max_cand_psi = max(max_rand_psi, float(d_round["greedy_value"]), psi_sd)
    min_cand_phi = min(min_rand_phi, float(a_res["greedy_value"]), phi_sa)

    d_upper_small = float(d_res["value"] + d_res["gap"])
    d_upper_mf = float(d_res["value"] + d_gap["gap"])
    a_lower_small = float(a_res["lower"])
    a_lower_mf = float(phi_wa - a_cert["gap_upper"])

    rel_d_bin = abs(float(d_round["value"]) - psi_sd) / max(1.0, abs(psi_sd))
    rel_a_bin = abs(float(a_res["binary_value"]) - phi_sa) / max(1.0, abs(phi_sa))
    rel_d_rel = abs(float(d_res["value"]) - psi_wd) / max(1.0, abs(psi_wd))
    rel_a_rel = abs(float(a_res["value"]) - phi_wa) / max(1.0, abs(phi_wa))

    verdicts = {
        "d_bracket_contains_exact": (
            "CONTAINS"
            if (d_logdet["lower"] <= psi_wd <= d_logdet["upper"] and rel_d_rel <= 1e-10)
            else "VIOLATES"
        ),
        "a_cert_contains_exact": (
            "CONTAINS"
            if (
                a_cert["phi_lower"] <= phi_wa
                and a_lower_mf <= min_cand_phi + 1e-10
                and a_cert["efficiency_lower"] <= (phi_wa - a_cert["gap_upper"]) / phi_wa + 1e-12
                and rel_a_rel <= 1e-10
            )
            else "VIOLATES"
        ),
        "d_binary_matches_exact": "CONTAINS" if rel_d_bin <= 1e-10 else "VIOLATES",
        "a_binary_matches_exact": "CONTAINS" if rel_a_bin <= 1e-10 else "VIOLATES",
        "d_upper_bounds_rand2000_and_greedy": (
            "CONTAINS"
            if (max_cand_psi <= d_upper_small + 1e-10 and max_cand_psi <= d_upper_mf + 1e-10)
            else "VIOLATES"
        ),
        "a_lower_bounds_rand2000_and_greedy": (
            "CONTAINS"
            if (min_cand_phi >= a_lower_small - 1e-10 and min_cand_phi >= a_lower_mf - 1e-10)
            else "VIOLATES"
        ),
    }

    return {
        "exact_psi_wD": psi_wd,
        "exact_phi_wA": phi_wa,
        "exact_psi_binary_D": psi_sd,
        "exact_phi_binary_A": phi_sa,
        "rel_err_d_relaxed": rel_d_rel,
        "rel_err_a_relaxed": rel_a_rel,
        "rel_err_d_binary": rel_d_bin,
        "rel_err_a_binary": rel_a_bin,
        "max_rand2000_psi": max_rand_psi,
        "min_rand2000_phi": min_rand_phi,
        "d_upper_small": d_upper_small,
        "d_upper_mf": d_upper_mf,
        "a_lower_small": a_lower_small,
        "a_lower_mf": a_lower_mf,
        "verdicts": verdicts,
    }


def run_instance(n_grid: int, device: torch.device, do_dense: bool) -> dict:
    n = n_grid * n_grid
    print(f"\n=== Running N={n_grid} (n={n}) on {device} ===", flush=True)
    lam = _laplacian_eigs_2d(n_grid, KAPPA, device)
    trace_gamma = float(lam.pow(-2).sum().item())
    gamma_norm_bound = float((1.0 / lam.min()).item())
    apply_inv = _make_spectral_op(lam, -1, chunk=8)
    apply_inv2 = _make_spectral_op(lam, -2, chunk=8)
    nodes = _sensor_indices(n_grid)

    out: dict = {
        "N": n_grid,
        "n": n,
        "m": M,
        "k": K_SENSORS,
        "kappa": KAPPA,
        "trace_gamma": trace_gamma,
        "gamma_norm_bound": gamma_norm_bound,
        "steps": {},
    }

    if do_dense:
        _sync(device)
        t0 = time.perf_counter()
        out["dst_dense_check"] = _check_dst_vs_dense(n_grid, apply_inv, apply_inv2, device)
        _sync(device)
        print(f"  [DST vs dense] {out['dst_dense_check']} ({time.perf_counter() - t0:.2f}s)", flush=True)

    # Step 0: build U = A^{-1} G^T, K = U^T U, K2 = U^T (A^{-2} U)
    _reset_gpu_peak(device)
    _sync(device)
    t0 = time.perf_counter()
    gt = torch.zeros((n, M), dtype=torch.float64, device=device)
    for col, (ia, jb) in enumerate(nodes):
        gt[ia * n_grid + jb, col] = 1.0
    U = apply_inv(gt)
    del gt
    K = U.T @ U
    K = 0.5 * (K + K.T)
    a2_u = apply_inv2(U)
    K2 = U.T @ a2_u
    K2 = 0.5 * (K2 + K2.T)
    del a2_u
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _sync(device)
    dt = time.perf_counter() - t0
    sigma2 = 0.1 * float(torch.diagonal(K).mean().item())
    sigma = math.sqrt(sigma2)
    u_bytes = U.numel() * U.element_size()
    out["sigma2"] = sigma2
    out["sigma"] = sigma
    out["U_bytes"] = u_bytes
    out["U_mb"] = u_bytes / (1024.0 * 1024.0)
    out["steps"]["build_U_K_K2"] = {
        "wall_s": dt,
        "peak_rss_mb": _peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(device),
    }
    print(f"  [build_U_K_K2] {dt:.2f}s, U={out['U_mb']:.1f} MB, sigma^2={sigma2:.6e}", flush=True)

    # Step 1a: D relaxed placement
    _reset_gpu_peak(device)
    _sync(device)
    t0 = time.perf_counter()
    d_res = sensor_placement(K, K_SENSORS, sigma=sigma)
    _sync(device)
    dt = time.perf_counter() - t0
    out["d_relaxed"] = {
        "value": float(d_res["value"]),
        "gap": float(d_res["gap"]),
        "iterations": int(d_res["iterations"]),
        "reason": str(d_res["reason"]),
    }
    out["steps"]["d_relaxed"] = {
        "wall_s": dt,
        "peak_rss_mb": _peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(device),
    }
    print(f"  [d_relaxed] val={d_res['value']:.6f}, gap={d_res['gap']:.3e} ({dt:.2f}s)", flush=True)

    # Step 1b: D logdet bounds (matrix-free, default probes=4000, lanczos_steps=10)
    _reset_gpu_peak(device)
    _sync(device)
    t0 = time.perf_counter()
    gen_d = torch.Generator(device=device).manual_seed(0)
    d_logdet = sensor_logdet_bounds(U, d_res["weights"], sigma=sigma, generator=gen_d)
    _sync(device)
    dt = time.perf_counter() - t0
    out["d_logdet_bounds"] = {
        "lower": float(d_logdet["lower"]),
        "upper": float(d_logdet["upper"]),
        "delta": float(d_logdet["delta"]),
        "quad_lower": float(d_logdet["quad_lower"]),
        "quad_upper": float(d_logdet["quad_upper"]),
        "probes": 4000,
        "lanczos_steps": 10,
        "eta": 0.1,
    }
    out["steps"]["d_logdet_bounds"] = {
        "wall_s": dt,
        "peak_rss_mb": _peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(device),
    }
    print(
        f"  [d_logdet_bounds] [{d_logdet['lower']:.4f}, {d_logdet['upper']:.4f}], delta={d_logdet['delta']} ({dt:.2f}s)",
        flush=True,
    )

    # Step 1c: D gap bound (matrix-free)
    _reset_gpu_peak(device)
    _sync(device)
    t0 = time.perf_counter()
    d_gap = sensor_gap_bound(U, d_res["weights"], K_SENSORS, sigma=sigma)
    _sync(device)
    dt = time.perf_counter() - t0
    out["d_gap_bound"] = {
        "gap": float(d_gap["gap"]),
        "cg_iterations": int(d_gap["cg_iterations"]),
    }
    out["steps"]["d_gap_bound"] = {
        "wall_s": dt,
        "peak_rss_mb": _peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(device),
    }
    print(f"  [d_gap_bound] gap={d_gap['gap']:.3e}, cg={d_gap['cg_iterations']} ({dt:.2f}s)", flush=True)

    # Step 1d: D rounding
    _reset_gpu_peak(device)
    _sync(device)
    t0 = time.perf_counter()
    d_round = sensor_round(
        K,
        K_SENSORS,
        sigma=sigma,
        weights=d_res["weights"],
        upper=float(d_res["value"] + d_res["gap"]),
    )
    _sync(device)
    dt = time.perf_counter() - t0
    out["d_round"] = {
        "subset": [int(x) for x in d_round["subset"].tolist()],
        "value": float(d_round["value"]),
        "greedy_value": float(d_round["greedy_value"]),
        "topk_value": float(d_round["topk_value"]),
        "start": str(d_round["start"]),
        "swaps": int(d_round["swaps"]),
        "loss": float(d_round["loss"]),
        "upper": float(d_res["value"] + d_res["gap"]),
        "reason": str(d_round["reason"]),
    }
    out["steps"]["d_round"] = {
        "wall_s": dt,
        "peak_rss_mb": _peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(device),
    }
    print(f"  [d_round] val={d_round['value']:.6f}, loss={d_round['loss']:.6f} ({dt:.2f}s)", flush=True)

    # Step 2a: A placement (relaxed + rounded)
    _reset_gpu_peak(device)
    _sync(device)
    t0 = time.perf_counter()
    a_res = sensor_a_placement(K, K2, trace_gamma, K_SENSORS, sigma=sigma)
    _sync(device)
    dt = time.perf_counter() - t0
    out["a_placement"] = {
        "value": float(a_res["value"]),
        "gap": float(a_res["gap"]),
        "lower": float(a_res["lower"]),
        "iterations": int(a_res["iterations"]),
        "reason": str(a_res["reason"]),
        "subset": [int(x) for x in a_res["subset"].tolist()],
        "binary_value": float(a_res["binary_value"]),
        "greedy_value": float(a_res["greedy_value"]),
        "topk_value": float(a_res["topk_value"]),
        "start": str(a_res["start"]),
        "swaps": int(a_res["swaps"]),
        "loss_bound": float(a_res["loss_bound"]),
        "greedy_bound": float(a_res["greedy_bound"]),
        "loss": float(a_res["loss"]),
    }
    out["steps"]["a_placement"] = {
        "wall_s": dt,
        "peak_rss_mb": _peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(device),
    }
    print(
        f"  [a_placement] relaxed={a_res['value']:.6e}, binary={a_res['binary_value']:.6e}, lower={a_res['lower']:.6e} ({dt:.2f}s)",
        flush=True,
    )

    # Step 2b: A certificate (matrix-free, default eps=0.1, delta=0.05)
    _reset_gpu_peak(device)
    _sync(device)
    t0 = time.perf_counter()
    gen_a = torch.Generator(device=device).manual_seed(0)
    a_cert = sensor_a_certificate(
        U,
        a_res["weights"],
        K_SENSORS,
        gamma_half=apply_inv,
        gamma_norm_bound=gamma_norm_bound,
        sigma=sigma,
        generator=gen_a,
    )
    _sync(device)
    dt = time.perf_counter() - t0
    out["a_certificate"] = {
        "gap_upper": float(a_cert["gap_upper"]),
        "phi_lower": float(a_cert["phi_lower"]),
        "efficiency_lower": float(a_cert["efficiency_lower"]),
        "probes": int(a_cert["probes"]),
        "delta": float(a_cert["delta"]),
        "cg_iterations": int(a_cert["cg_iterations"]),
    }
    out["steps"]["a_certificate"] = {
        "wall_s": dt,
        "peak_rss_mb": _peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(device),
    }
    print(
        f"  [a_certificate] eff_lower={a_cert['efficiency_lower']:.6f}, probes={a_cert['probes']}, cg={a_cert['cg_iterations']} ({dt:.2f}s)",
        flush=True,
    )

    if do_dense:
        _sync(device)
        t0 = time.perf_counter()
        out["dense_check"] = _run_dense_checks(
            n_grid, nodes, sigma, d_res, d_logdet, d_gap, d_round, a_res, a_cert, device
        )
        _sync(device)
        out["steps"]["dense_check"] = {
            "wall_s": time.perf_counter() - t0,
            "peak_rss_mb": _peak_rss_mb(),
            "gpu_peak_mb": _gpu_peak_mb(device),
        }
        print(f"  [dense_check] verdicts={out['dense_check']['verdicts']} ({out['steps']['dense_check']['wall_s']:.2f}s)", flush=True)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--out-dir", default="reports/p8-sensor-1e6")
    parser.add_argument("--only-n40", action="store_true")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()
    results = {
        "device": str(device),
        "dtype": "float64",
        "N40": run_instance(40, device, do_dense=True),
    }
    if not args.only_n40:
        results["N1000"] = run_instance(1000, device, do_dense=False)
    total_wall_s = time.perf_counter() - t_total

    runtime = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_memory_mb": (
            torch.cuda.get_device_properties(device).total_memory / (1024.0 * 1024.0)
            if device.type == "cuda"
            else None
        ),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "total_wall_s": total_wall_s,
        "peak_rss_mb": _peak_rss_mb(),
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {total_wall_s:.2f}s -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
