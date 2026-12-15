"""CPU cost report for §251 matrix-free CG adjoint vs Woodbury (§249)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from torchoed import entropic_d_layer
from torchoed.solvers.differentiable import _entropic_cg_solve


def _peak_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        hproc = k32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.PeakWorkingSetSize / (1024 * 1024)
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024.0


def _current_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        hproc = k32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.WorkingSetSize / (1024 * 1024)
    return _peak_rss_mb()


def _worker(m: int, p: int, tau: float, adjoint: str, adjoint_tol: float, grad_path: str) -> None:
    gen = torch.Generator().manual_seed(251 + m + p)
    F = torch.randn(m, p, generator=gen, dtype=torch.float64, requires_grad=True)
    upstream = torch.randn(m, generator=gen, dtype=torch.float64)

    rss_before = _current_rss_mb()
    t0 = time.perf_counter()
    out = entropic_d_layer(F, tau, adjoint=adjoint, adjoint_tol=adjoint_tol)
    t1 = time.perf_counter()
    (out["weights"] @ upstream).backward()
    t2 = time.perf_counter()
    rss_peak_inc = max(0.0, _peak_rss_mb() - rss_before)

    cg_iters = None
    e_grad = None
    if adjoint == "cg":
        w = out["weights"].detach()
        M = F.detach().mT @ (w[:, None] * F.detach())
        chol = torch.linalg.cholesky(M)
        whitened = torch.linalg.solve_triangular(chol, F.detach().mT, upper=False).mT
        inv_rows = torch.linalg.solve_triangular(chol.mT, whitened.mT, upper=True).mT
        _, _, e_grad, cg_iters = _entropic_cg_solve(
            F.detach(), w, whitened, inv_rows, tau, upstream, tol=adjoint_tol
        )

    torch.save(F.grad.detach(), grad_path)
    print(
        json.dumps(
            {
                "forward_s": t1 - t0,
                "backward_s": t2 - t1,
                "peak_rss_inc_mb": rss_peak_inc,
                "cg_iters": cg_iters,
                "e_grad": e_grad,
            }
        )
    )


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _main_sha() -> str:
    for ref in ("origin/main", "main"):
        try:
            return subprocess.check_output(
                ["git", "rev-parse", ref], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            pass
    return "unknown"


def _run_method(m: int, p: int, tau: float, adjoint: str, adjoint_tol: float, grad_path: str, timeout_s: int):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--m",
        str(m),
        "--p",
        str(p),
        "--tau",
        str(tau),
        "--adjoint",
        adjoint,
        "--adjoint-tol",
        str(adjoint_tol),
        "--grad-path",
        grad_path,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=True)
        return json.loads(res.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--m", type=int)
    parser.add_argument("--p", type=int)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--adjoint", type=str)
    parser.add_argument("--adjoint-tol", type=float, default=1e-8)
    parser.add_argument("--grad-path", type=str)
    args = parser.parse_args()

    if args.worker:
        _worker(args.m, args.p, args.tau, args.adjoint, args.adjoint_tol, args.grad_path)
        return

    tau = 0.1
    adjoint_tol = 1e-8
    row_timeout_s = 180
    print(f"CPU: {_cpu_model()}")
    print(f"Threads: {torch.get_num_threads()} (logical CPUs: {os.cpu_count()})")
    print(f"OS: {platform.platform()}")
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"main SHA: {_main_sha()}")
    print()

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for m in (10_000, 100_000):
            for p in (10, 20, 30):
                wb_path = str(Path(tmp) / f"wb_{m}_{p}.pt")
                cg_path = str(Path(tmp) / f"cg_{m}_{p}.pt")
                wb = _run_method(m, p, tau, "woodbury", adjoint_tol, wb_path, row_timeout_s)
                cg = _run_method(m, p, tau, "cg", adjoint_tol, cg_path, row_timeout_s)
                grad_diff = None
                if wb is not None and cg is not None:
                    g_wb = torch.load(wb_path, weights_only=True)
                    g_cg = torch.load(cg_path, weights_only=True)
                    grad_diff = float((g_cg - g_wb).norm())
                rows.append((m, p, wb, cg, grad_diff))
                print(
                    f"m={m} p={p}: wb={wb} | cg={cg} | grad_diff={grad_diff}",
                    flush=True,
                )

    print("\n| m | p | fwd wb (s) | bwd wb (s) | RSS wb (MB) | fwd cg (s) | bwd cg (s) | RSS cg (MB) | CG iters | final E_grad | ||g_cg - g_wb||_F |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, p, wb, cg, grad_diff in rows:
        wb_str = (
            f"{wb['forward_s']:.3f} | {wb['backward_s']:.3f} | {wb['peak_rss_inc_mb']:.1f}"
            if wb is not None
            else "NOT_RUN | NOT_RUN | NOT_RUN"
        )
        cg_str = (
            f"{cg['forward_s']:.3f} | {cg['backward_s']:.3f} | {cg['peak_rss_inc_mb']:.1f} | {cg['cg_iters']} | {cg['e_grad']:.2e}"
            if cg is not None
            else "NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN"
        )
        diff_str = f"{grad_diff:.2e}" if grad_diff is not None else "NOT_RUN"
        print(f"| {m} | {p} | {wb_str} | {cg_str} | {diff_str} |")


if __name__ == "__main__":
    main()
