"""CPU iteration and wall-time scaling of e_optimal_design (§177) over polynomial grids."""
from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch

from torchoed import e_optimal_design


def _cpu_model() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or platform.machine()


def main() -> None:
    torch.set_num_threads(4)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    t0_all = time.perf_counter()
    rows = []
    for d in (2, 3, 4):
        p = d + 1
        for N in (101, 1001):
            x = torch.linspace(-1.0, 1.0, N, dtype=torch.float64)
            F = torch.stack([x ** k for k in range(p)], dim=1)
            t0 = time.perf_counter()
            res = e_optimal_design(F, tol=1e-3, max_iter=50_000)
            elapsed = time.perf_counter() - t0
            w = res["weights"]
            mask = w > 1e-3
            pos = [round(float(v), 6) for v in x[mask][:8]]
            val, upper, eb = float(res["value"]), float(res["upper"]), float(res["efficiency_bound"])
            reason = "certified" if eb >= 1.0 - 1e-3 else "max_iter"
            if d == 2:
                oracle = "PASS" if (val <= 0.2 + 1e-12 <= upper + 1e-12) else "FAIL"
            else:
                oracle = "value<=upper" if val <= upper + 1e-12 else "FAIL"
            row = {
                "d": d, "p": p, "N": N,
                "iterations": int(res["iterations"]),
                "seconds": round(elapsed, 3),
                "value": val, "upper": upper, "efficiency_bound": eb,
                "reason": reason,
                "num_weights_gt_1e3": int(mask.sum().item()),
                "support_x": pos,
                "oracle": oracle,
            }
            rows.append(row)
            print(f"d={d} N={N}: iter={row['iterations']} s={row['seconds']} eb={eb:.6f} {reason} {oracle}", flush=True)
    total_s = round(time.perf_counter() - t0_all, 3)
    out = {
        "git_sha": sha,
        "cpu_model": _cpu_model(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "threads": 4,
        "tol": 1e-3,
        "max_iter": 50_000,
        "total_seconds": total_s,
        "rows": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {total_s}s", flush=True)


if __name__ == "__main__":
    main()
