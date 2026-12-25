"""S1-M2 CUDA maximin I: seeded rounds + §332 + op-level profile outside locals (#2347)."""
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
import torchoed.solvers.interior_point as ip_mod
import torchoed.solvers.maximin as maximin_mod


def _make_B(K: int, device: torch.device) -> torch.Tensor:
    b0 = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64, device=device)
    return b0.unsqueeze(0).expand(K, 2, 2).contiguous()


def _wrap_timer(mod, attr: str, bucket: dict[str, float], key: str):
    if not hasattr(mod, attr):
        return None
    orig = getattr(mod, attr)

    def wrapped(*args, **kwargs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig(*args, **kwargs)
        torch.cuda.synchronize()
        bucket[key] = bucket.get(key, 0.0) + (time.perf_counter() - t0)
        return out

    setattr(mod, attr, wrapped)
    return orig


def _top_ops(prof, attr: str, k: int = 15) -> list[dict]:
    avgs = sorted(prof.key_averages(), key=lambda e: getattr(e, attr), reverse=True)[:k]
    return [{"name": e.key, "calls": int(e.count), "self_ms": getattr(e, attr) / 1000.0,
             "total_ms": (e.cuda_time_total if "cuda" in attr else e.cpu_time_total) / 1000.0} for e in avgs]


def _run_one(profile: bool) -> dict:
    device = torch.device("cuda")
    F_m1 = load_case("S1-M1")
    _ = maximin_design(F_m1.to(device), "I", B=_make_B(F_m1.shape[0], device), method="interior", screen=True)
    torch.cuda.synchronize()

    F_m2 = load_case("S1-M2")
    in_sha, B_m2, F_m2_dev = digest(F_m2), _make_B(F_m2.shape[0], device), F_m2.to(device)
    torch.cuda.synchronize()

    timings: dict[str, float] = {}
    targets = [(maximin_mod, "_maximin_locals", "locals_s"), (ip_mod, "_maximin_screen_lev", "screen_lev_s"),
               (ip_mod, "_maximin_screen_i", "screen_i_s"), (ip_mod, "_maximin_ratio_certified_i", "cert_i_s")]
    saved = [(m, a, _wrap_timer(m, a, timings, k)) for m, a, k in targets]
    try:
        if profile:
            acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=acts, record_shapes=False) as prof:
                c0, t0 = time.process_time(), time.perf_counter()
                res = maximin_design(F_m2_dev, "I", B=B_m2, method="interior", screen=True)
                torch.cuda.synchronize()
                wall_s, cpu_s = time.perf_counter() - t0, time.process_time() - c0
            top_cuda = _top_ops(prof, "self_cuda_time_total")
            top_cpu = _top_ops(prof, "self_cpu_time_total")
        else:
            c0, t0 = time.process_time(), time.perf_counter()
            res = maximin_design(F_m2_dev, "I", B=B_m2, method="interior", screen=True)
            torch.cuda.synchronize()
            wall_s, cpu_s = time.perf_counter() - t0, time.process_time() - c0
            top_cuda, top_cpu = None, None
    finally:
        for m, a, orig in saved:
            if orig is not None:
                setattr(m, a, orig)

    out = {
        "input_sha256": in_sha, "wall_s": wall_s, "cpu_s": cpu_s, "wrapped_s": timings,
        "reason": str(res["reason"]), "iterations": int(res["iterations"]),
        "screened": int(res.get("screened", 0)),
        "ratio_bound_certified": float(res.get("ratio_bound_certified", res["ratio_bound"])),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
    }
    if profile:
        out["top_self_cuda"], out["top_self_cpu"] = top_cuda, top_cpu
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    check_out = subprocess.check_output([sys.executable, "benchmarks/s1/cases.py", "--check"], cwd=REPO).decode().strip()
    row = _run_one(args.profile)
    payload = {"label": args.label, "sha": sha, "s1_check": check_out, "gpu": torch.cuda.get_device_name(0),
               "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
               "threads": torch.get_num_threads(), **row}
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.label}] wall={row['wall_s']:.3f}s cpu={row['cpu_s']:.3f}s it={row['iterations']} "
          f"screened={row['screened']} rb={row['ratio_bound_certified']:.12f} wrapped={row['wrapped_s']}", flush=True)


if __name__ == "__main__":
    main()
