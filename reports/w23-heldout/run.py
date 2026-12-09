"""Week 23 frozen held-out run: H63, H64, H65 (once, as-is)."""
import json, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed import approximate_design, maximin_design


def _cpu():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or platform.machine()


def _run_h63():
    x = -1.0 + 2.0 * torch.arange(100001, dtype=torch.float64) / 100000.0
    F = torch.stack([torch.ones_like(x), x, x * x], dim=1)
    t0 = time.perf_counter()
    res = approximate_design(F, "D")
    dt = time.perf_counter() - t0
    w = res["weights"]
    M = F.T @ (w[:, None] * F)
    metric = float((torch.linalg.det(M) / (4.0 / 27.0)) ** (1.0 / 3.0))
    return dict(case="H63", metric=metric, verdict="MATCH" if metric >= 1 - 1e-6 else "NO_MATCH",
                certificate=float(res["efficiency_bound"]), iterations=int(res["iterations"]),
                weight_sum=float(w.sum()), nonnegative=bool((w >= 0).all()), seconds=round(dt, 4))


def _run_h64():
    F = torch.tensor([[[0, 2], [3, 0], [1, 0], [0, 1], [0.5, 0]],
                      [[0, 1], [1, 0], [2, 0], [0, 0.5], [0.5, 0]]], dtype=torch.float64)
    t0 = time.perf_counter()
    res = maximin_design(F, "D")
    dt = time.perf_counter() - t0
    w = res["weights"]
    R = min(float((torch.linalg.det(F[j].T @ (w[:, None] * F[j])) / c) ** 0.5) for j, c in enumerate((9.0, 1.0)))
    metric = R / ((35.0 / 59.0) ** 0.5)
    return dict(case="H64", metric=metric, verdict="MATCH" if metric >= 1 - 1e-6 else "NO_MATCH",
                certificate=float(res["ratio_bound"]), worst_efficiency_lower=float(res["worst_efficiency_lower"]),
                iterations=int(res["iterations"]), reason=res["reason"],
                weight_sum=float(w.sum()), nonnegative=bool((w >= 0).all()), seconds=round(dt, 4))


def _run_h65():
    F = torch.tensor([[[0, 2], [7, 0], [1, 0], [0, 1], [3, 0]],
                      [[0, 2], [1, 0], [7, 0], [0, 1], [3, 0]]], dtype=torch.float64)
    t0 = time.perf_counter()
    res = maximin_design(F, "A")
    dt = time.perf_counter() - t0
    w = res["weights"]
    T = max(float(torch.trace(torch.linalg.inv(F[j].T @ (w[:, None] * F[j])))) / (81.0 / 196.0) for j in range(2))
    metric = (2401.0 / 2025.0) / T
    return dict(case="H65", metric=metric, verdict="MATCH" if metric >= 1 - 1e-6 else "NO_MATCH",
                certificate=float(res["ratio_bound"]), worst_efficiency_lower=float(res["worst_efficiency_lower"]),
                iterations=int(res["iterations"]), reason=res["reason"],
                weight_sum=float(w.sum()), nonnegative=bool((w >= 0).all()), seconds=round(dt, 4))


if __name__ == "__main__":
    t0 = time.perf_counter()
    cases = [_run_h63(), _run_h64(), _run_h65()]
    out = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               cpu_model=_cpu(), python=sys.version.split()[0], torch=torch.__version__,
               total_seconds=round(time.perf_counter() - t0, 4), cases=cases)
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
