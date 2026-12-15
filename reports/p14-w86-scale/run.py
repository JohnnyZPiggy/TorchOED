"""P14 W86 scaling (m = 10^4..10^6) and sketch distortion on frozen W87 features (#1818)."""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from torchoed.selection import select_subset_greedy

OUT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT.parent / ".sae-p14-w87" / "cache"


def _peak_rss_mb() -> float:
    if os.name == "nt":
        class _PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = _PMC(cb=ctypes.sizeof(_PMC))
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    import resource
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _load_w87_pool() -> torch.Tensor:
    feat_path = DEFAULT_CACHE / "smollm2_banking77_features.pt"
    if feat_path.exists():
        cached = torch.load(feat_path, map_location="cpu", weights_only=False)
    else:
        from benchmarks.p14.run import _extract_features
        cached = _extract_features(DEFAULT_CACHE)
    return cached["h_pool"].to(torch.float64)


def _logdet_and_eigs(M: torch.Tensor) -> tuple[float, torch.Tensor]:
    gram = M.T @ M
    eigs = torch.linalg.eigvalsh(0.5 * (gram + gram.T)).clamp_min(0.0)
    return float(torch.log1p(eigs).sum().item()), eigs


def run_scaling() -> list[dict]:
    rows = []
    for m in (10_000, 100_000, 1_000_000):
        X = torch.randn(m, 64, generator=torch.Generator().manual_seed(86), dtype=torch.float64)
        plain_sub = None
        for method in ("plain", "lazy", "stochastic"):
            kw: dict = {"ridge": 1.0, "method": method}
            if method == "stochastic":
                kw.update(eta=0.1, generator=torch.Generator().manual_seed(0))
            t0 = time.perf_counter()
            res = select_subset_greedy(X, 100, **kw)
            wall = time.perf_counter() - t0
            if method == "plain":
                plain_sub = res["subset"]
            rows.append({
                "m": m, "method": method, "wall_s": round(wall, 4), "evaluations": int(res["evaluations"]),
                "objective": float(res["objective"]), "upper": float(res["upper"]), "gap": float(res["gap"]),
                "rel_gap": float(res["gap"] / res["upper"]) if res["upper"] > 0.0 else 0.0,
                "lazy_eq_plain": (bool(torch.equal(res["subset"], plain_sub)) if method == "lazy" else None),
                "peak_rss_mb": round(_peak_rss_mb(), 1),
            })
        del X
    return rows


def run_sketch() -> list[dict]:
    G = _load_w87_pool()
    m_pool, D = G.shape
    _, S_sv, Vh = torch.linalg.svd(G, full_matrices=False)
    rank_G = int((S_sv > 1e-12 * S_sv[0]).sum().item())
    U = Vh[:rank_G].T  # (D, rank_G)
    rows = []
    for r in (16, 64, 128):
        Pi = torch.randn((r, D), generator=torch.Generator().manual_seed(0), dtype=torch.float64) / math.sqrt(r)
        M = U.T @ (Pi.T @ Pi) @ U
        eps = float((torch.linalg.eigvalsh(0.5 * (M + M.T)) - 1.0).abs().max().item())
        X_sk = G @ Pi.T
        void = eps >= 1.0
        for k in (200, 2000):
            res = select_subset_greedy(X_sk, k, ridge=1.0, method="lazy")
            sub = res["subset"]
            f_true, t_eigs = _logdet_and_eigs(G[sub])
            f_sk = float(res["objective"])
            if void:
                mult_ok = add_ok = add_tr = add_rk = mult_lo = mult_hi = None
            else:
                mult_lo, mult_hi = (1.0 - eps) * f_true, (1.0 + eps) * f_true
                mult_ok = (mult_lo - 1e-12 <= f_sk <= mult_hi + 1e-12)
                add_tr = (eps / (1.0 - eps)) * float((t_eigs / (1.0 + t_eigs)).sum().item())
                rk_s = int((t_eigs > 1e-12 * t_eigs.max()).sum().item())
                add_rk = rk_s * (-math.log(1.0 - eps))
                add_ok = abs(f_sk - f_true) <= min(add_tr, add_rk) + 1e-12
            rows.append({
                "m_pool": m_pool, "D": D, "rank_G": rank_G, "r": r, "k": k, "epsilon": eps, "bounds_void": void,
                "f_true": f_true, "f_sketch": f_sk, "abs_diff": abs(f_sk - f_true),
                "rel_diff": abs(f_sk - f_true) / f_true if f_true > 0.0 else 0.0,
                "mult_lo": mult_lo, "mult_hi": mult_hi, "mult_holds": mult_ok,
                "add_trace_bound": add_tr, "add_rank_bound": add_rk, "add_holds": add_ok,
            })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    scaling = run_scaling()
    sketch = run_sketch()
    total_s = round(time.perf_counter() - t0, 2)
    out = {
        "env": {"cpu": platform.processor(), "threads": torch.get_num_threads(), "os": platform.platform(),
                "python": platform.python_version(), "torch": torch.__version__, "git_head": sha, "wall_s": total_s},
        "scaling": scaling, "sketch": sketch,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_DIR / 'results.json'} in {total_s}s (peak RSS {_peak_rss_mb():.1f} MB)")


if __name__ == "__main__":
    main()
