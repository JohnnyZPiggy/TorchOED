"""S1-M2 warm-started _maximin_locals (#2145) on CUDA (#2158)."""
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


def _bench_one(F_cuda: torch.Tensor, crit: str, screen: bool) -> dict:
    # Warm-up (not timed)
    _ = maximin_design(F_cuda, crit, method="interior", screen=screen)
    torch.cuda.synchronize()

    locals_s = 0.0
    orig_locals = maximin_mod._maximin_locals

    def wrapped_locals(*args, **kwargs):
        nonlocal locals_s
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_locals(*args, **kwargs)
        torch.cuda.synchronize()
        locals_s += time.perf_counter() - t0
        return out

    maximin_mod._maximin_locals = wrapped_locals
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = maximin_design(F_cuda, crit, method="interior", screen=screen)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
    finally:
        maximin_mod._maximin_locals = orig_locals

    return {
        "crit": crit,
        "screen": screen,
        "wall_s": wall_s,
        "locals_s": locals_s,
        "ratio_bound": float(res["ratio_bound"]),
        "reason": res["reason"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    check_out = subprocess.check_output([sys.executable, "benchmarks/s1/cases.py", "--check"], cwd=REPO).decode().strip()
    F = load_case("S1-M2")
    in_sha = digest(F)
    F_cuda = F.cuda()
    torch.cuda.synchronize()

    rows = []
    for crit in ("D", "A"):
        for screen in (False, True):
            row = _bench_one(F_cuda, crit, screen)
            rows.append(row)
            print(f"[{args.label}] {crit} screen={screen}: wall={row['wall_s']:.3f}s locals={row['locals_s']:.3f}s rb={row['ratio_bound']:.12f} {row['reason']}", flush=True)

    payload = {
        "label": args.label,
        "sha": sha,
        "s1_check": check_out,
        "input_sha256": in_sha,
        "gpu": torch.cuda.get_device_name(0),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
