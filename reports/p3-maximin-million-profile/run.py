"""P3 / P5 / RQ3 GPU vs CPU phase time split for active-set maximin at m = 1e6 (#2075)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import torch

from torchoed import maximin_design
import torchoed.solvers.interior_point as ip_mod
import torchoed.solvers.maximin as maximin_mod

TOL = 1e-6
MIB = float(1 << 20)
CAP_SECONDS = 1800


def _exp_decay_F(m: int, K: int = 60) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)[:, None]
    e = torch.exp(-b * x[None, :])
    return torch.stack((e, -x[None, :] * e), dim=-1)


def _arg_shape(args: tuple, kwargs: dict) -> list[int] | str:
    val = args[0] if args else next(iter(kwargs.values()), None)
    if isinstance(val, torch.Tensor):
        return list(val.shape)
    return type(val).__name__


def _install_timers(is_cuda: bool, dev: torch.device) -> tuple[dict, callable]:
    stats = {
        name: {
            "seconds": 0.0,
            "calls": 0,
            "first3_shapes": [],
            "nested_in_locals_seconds": 0.0,
            "nested_in_locals_calls": 0,
        }
        for name in (
            "_maximin_locals",
            "_maximin_interior",
            "_maximin_evaluate",
            "approximate_design",
        )
    }
    depth = {"locals": 0}
    originals = [
        (maximin_mod, "_maximin_locals", maximin_mod._maximin_locals),
        (maximin_mod, "_maximin_interior", maximin_mod._maximin_interior),
        (ip_mod, "_maximin_evaluate", ip_mod._maximin_evaluate),
        (maximin_mod, "approximate_design", maximin_mod.approximate_design),
    ]

    def _make_wrapper(name: str, fn):
        def _wrapped(*args, **kwargs):
            rec = stats[name]
            if len(rec["first3_shapes"]) < 3:
                rec["first3_shapes"].append(_arg_shape(args, kwargs))
            in_locals = depth["locals"] > 0
            if name == "_maximin_locals":
                depth["locals"] += 1
            if is_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                if is_cuda:
                    torch.cuda.synchronize(dev)
                dt = time.perf_counter() - t0
                rec["seconds"] += dt
                rec["calls"] += 1
                if in_locals and name != "_maximin_locals":
                    rec["nested_in_locals_seconds"] += dt
                    rec["nested_in_locals_calls"] += 1
                if name == "_maximin_locals":
                    depth["locals"] -= 1
        return _wrapped

    for mod, attr, fn in originals:
        setattr(mod, attr, _make_wrapper(attr, fn))

    def _restore() -> None:
        for mod, attr, fn in originals:
            setattr(mod, attr, fn)

    return stats, _restore


def _run_worker(spec: dict) -> dict:
    dev = torch.device(spec["device"])
    is_cuda = dev.type == "cuda"
    if not is_cuda:
        torch.set_num_threads(1)
    F_cpu = _exp_decay_F(spec["m"], spec["K"])
    F = F_cpu.to(dev) if is_cuda else F_cpu
    stats, restore = _install_timers(is_cuda, dev)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    try:
        res = maximin_design(F, spec["criterion"], method="interior", tol=TOL)
    except Exception as exc:
        restore()
        last_line = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
        return {
            **spec,
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {last_line}",
            "wall_seconds": time.perf_counter() - t0,
        }
    finally:
        restore()
    if is_cuda:
        torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if is_cuda else 0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    loc_s = stats["_maximin_locals"]["seconds"]
    int_total_s = stats["_maximin_interior"]["seconds"]
    int_non_nested_s = int_total_s - stats["_maximin_interior"]["nested_in_locals_seconds"]
    eval_total_s = stats["_maximin_evaluate"]["seconds"]
    eval_non_nested_s = eval_total_s - stats["_maximin_evaluate"]["nested_in_locals_seconds"]
    approx_s = stats["approximate_design"]["seconds"]
    other_s = wall - (loc_s + int_non_nested_s + eval_non_nested_s)

    phases = {
        "_maximin_locals": {
            **stats["_maximin_locals"],
            "pct_wall": 100.0 * loc_s / wall if wall > 0 else 0.0,
        },
        "_maximin_interior": {
            **stats["_maximin_interior"],
            "non_nested_seconds": int_non_nested_s,
            "pct_wall": 100.0 * int_non_nested_s / wall if wall > 0 else 0.0,
        },
        "_maximin_evaluate": {
            **stats["_maximin_evaluate"],
            "non_nested_seconds": eval_non_nested_s,
            "pct_wall": 100.0 * eval_non_nested_s / wall if wall > 0 else 0.0,
        },
        "approximate_design": {
            **stats["approximate_design"],
            "pct_wall": 100.0 * approx_s / wall if wall > 0 else 0.0,
            "pct_locals": 100.0 * approx_s / loc_s if loc_s > 0 else 0.0,
        },
        "other": {
            "seconds": other_s,
            "pct_wall": 100.0 * other_s / wall if wall > 0 else 0.0,
        },
    }
    passed = res["reason"] == "certified" and float(res["ratio_bound"]) >= 1.0 - TOL
    return {
        **spec,
        "status": "PASS" if passed else "FAIL",
        "wall_seconds": wall,
        "iterations": int(res["iterations"]),
        "reason": str(res["reason"]),
        "ratio_bound": float(res["ratio_bound"]),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "max_memory_allocated": peak_vram,
        "max_memory_mib": peak_vram / MIB,
        "peak_rss_bytes": int(rss_kb) * 1024,
        "peak_rss_mib": (int(rss_kb) * 1024) / MIB,
        "phases": phases,
    }


def _gpu_vram_mb() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "n/a"


def _run_subprocess(spec: dict) -> dict:
    cap = spec["cap_seconds"]
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(spec)]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    last_log = t0
    while proc.poll() is None:
        now = time.perf_counter()
        elapsed = now - t0
        if elapsed > cap:
            proc.kill()
            proc.wait()
            print(f"[{spec['id']}] NOT_RUN timeout > {cap}s ({elapsed:.1f}s)", flush=True)
            return {**spec, "status": "NOT_RUN", "reason": f"timeout > {cap}s", "wall_seconds": elapsed}
        if now - last_log >= 60.0:
            rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            print(f"[{spec['id']}] elapsed={elapsed:.0f}s vram_mb=({_gpu_vram_mb()}) rss_kb={rss}", flush=True)
            last_log = now
        time.sleep(1.0)
    out, err = proc.communicate()
    if proc.returncode != 0:
        last_line = err.strip().splitlines()[-1] if err.strip() else f"returncode {proc.returncode}"
        print(f"[{spec['id']}] FAIL rc={proc.returncode}: {last_line}", flush=True)
        return {
            **spec,
            "status": "FAIL",
            "error": last_line,
            "wall_seconds": time.perf_counter() - t0,
        }
    row = json.loads(out.strip().splitlines()[-1])
    ph = row.get("phases", {})
    print(
        f"[{spec['id']}] {row['status']} wall={row.get('wall_seconds', 0):.2f}s "
        f"locals={ph.get('_maximin_locals', {}).get('seconds', 0):.2f}s "
        f"interior={ph.get('_maximin_interior', {}).get('non_nested_seconds', 0):.2f}s "
        f"eval={ph.get('_maximin_evaluate', {}).get('non_nested_seconds', 0):.2f}s "
        f"other={ph.get('other', {}).get('seconds', 0):.2f}s "
        f"ratio={row.get('ratio_bound', 0):.7f}",
        flush=True,
    )
    return row


def _specs() -> list[dict]:
    rows = []
    for dev, prefix in (("cuda", "cuda"), ("cpu", "cpu1t")):
        for crit in ("D", "A"):
            rows.append({
                "id": f"{prefix}:exp_decay:{crit}:m1000001",
                "device": dev,
                "family": "exp_decay",
                "criterion": crit,
                "K": 60,
                "m": 1_000_001,
                "p": 2,
                "tol": TOL,
                "cap_seconds": CAP_SECONDS,
            })
    return rows


def _env_meta(library_sha: str) -> dict:
    driver = "n/a"
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
    except Exception:
        pass
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    gpu_mem = int(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else 0
    return {
        "issue": 2075,
        "library_sha": library_sha,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": gpu_name,
        "gpu_total_mib": round(gpu_mem / MIB, 2),
        "driver_version": driver,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "tol": TOL,
        "cap_seconds": CAP_SECONDS,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", type=str, default=None)
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results.json"))
    ap.add_argument("--library-sha", type=str, default="8b829a54f54d9d7274ba7c0c81ce18bca960f533")
    args = ap.parse_args()
    if args.worker_json:
        print(json.dumps(_run_worker(json.loads(args.worker_json))), flush=True)
        return
    out_path = Path(args.out)
    payload = {"meta": _env_meta(args.library_sha), "rows": []}
    for spec in _specs():
        row = _run_subprocess(spec)
        payload["rows"].append(row)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
