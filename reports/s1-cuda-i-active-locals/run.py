"""S1-M2 maximin I on CUDA/CPU: active-set locals base vs head (#2327)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch

REPO = Path.cwd()
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.s1.cases import digest, load_case
from torchoed import maximin_design
import torchoed.solvers.maximin as maximin_mod


def _make_B(K: int, device: torch.device) -> torch.Tensor:
    b0 = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64, device=device)
    return b0.unsqueeze(0).expand(K, 2, 2).contiguous()


def _run_one(device_str: str) -> dict:
    is_cuda = device_str == "cuda"
    if not is_cuda:
        torch.set_num_threads(1)
    device = torch.device("cuda" if is_cuda else "cpu")

    F_m1 = load_case("S1-M1")
    B_m1 = _make_B(F_m1.shape[0], device)
    F_m1_dev = F_m1.to(device)
    if is_cuda:
        _ = maximin_design(F_m1_dev, "I", B=B_m1, method="interior", screen=True)
        torch.cuda.synchronize()

    F_m2 = load_case("S1-M2")
    in_sha = digest(F_m2)
    B_m2 = _make_B(F_m2.shape[0], device)
    F_m2_dev = F_m2.to(device)
    if is_cuda:
        torch.cuda.synchronize()

    locals_s = 0.0
    orig_locals = maximin_mod._maximin_locals

    def wrapped_locals(*args, **kwargs):
        nonlocal locals_s
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_locals(*args, **kwargs)
        if is_cuda:
            torch.cuda.synchronize()
        locals_s += time.perf_counter() - t0
        return out

    maximin_mod._maximin_locals = wrapped_locals
    try:
        if is_cuda:
            torch.cuda.synchronize()
        c0 = time.process_time()
        t0 = time.perf_counter()
        res = maximin_design(F_m2_dev, "I", B=B_m2, method="interior", screen=True)
        if is_cuda:
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        cpu_s = time.process_time() - c0
    finally:
        maximin_mod._maximin_locals = orig_locals

    return {
        "device": device_str,
        "input_sha256": in_sha,
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "locals_s": locals_s,
        "reason": str(res["reason"]),
        "iterations": int(res["iterations"]),
        "ratio_bound_certified": float(res["ratio_bound"]),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA not available"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    check_out = subprocess.check_output(
        [sys.executable, "benchmarks/s1/cases.py", "--check"], cwd=REPO
    ).decode().strip()
    row = _run_one(args.device)
    payload = {
        "label": args.label,
        "sha": sha,
        "s1_check": check_out,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        **row,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.label}] {args.device}: wall={row['wall_s']:.3f}s cpu={row['cpu_s']:.3f}s "
          f"locals={row['locals_s']:.3f}s it={row['iterations']} rb={row['ratio_bound_certified']:.12f} "
          f"we={row['worst_efficiency_lower']:.12f} {row['reason']}", flush=True)


if __name__ == "__main__":
    main()
