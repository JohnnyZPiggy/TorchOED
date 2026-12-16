"""P3 / P5 GPU benchmark: active-set maximin on CUDA at m = 1e5 and 1e6 (#2003)."""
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

from torchoed import maximin_certificate, maximin_design

TOL = 1e-6
MIB = float(1 << 20)
CAP_SECONDS = 1800


def _exp_decay_F(m: int, K: int = 60) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)[:, None]
    e = torch.exp(-b * x[None, :])
    return torch.stack((e, -x[None, :] * e), dim=-1)


def _random_F(K: int, m: int, p: int = 2, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((K, m, p), generator=gen, dtype=torch.float64)


def _build_F(spec: dict) -> torch.Tensor:
    if spec["family"] == "exp_decay":
        return _exp_decay_F(spec["m"], spec["K"])
    return _random_F(spec["K"], spec["m"], spec["p"], spec["seed"])


def _run_worker(spec: dict) -> dict:
    dev = torch.device(spec["device"])
    if dev.type == "cpu":
        torch.set_num_threads(1)
    F_cpu = _build_F(spec)
    F = F_cpu.to(dev) if dev.type == "cuda" else F_cpu
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    try:
        res = maximin_design(F, spec["criterion"], method="interior", tol=TOL)
    except Exception as exc:
        last_line = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
        return {
            **spec,
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {last_line}",
            "wall_seconds": time.perf_counter() - t0,
        }
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    w_cpu = res["weights"].detach().to(device="cpu", dtype=torch.float64)
    lam_cpu = res["lam"].detach().to(device="cpu", dtype=torch.float64)
    support_size = int((w_cpu > 1e-9).sum().item())
    cpu_recheck = None
    if spec["m"] <= 100_001:
        if dev.type == "cuda":
            del F
            torch.cuda.empty_cache()
        cert = maximin_certificate(F_cpu, w_cpu, spec["criterion"], lam=lam_cpu)
        cpu_recheck = {
            "ratio_bound": float(cert["ratio_bound"]),
            "worst_efficiency_lower": float(cert["worst_efficiency_lower"]),
            "ratio_bound_abs_diff": abs(float(cert["ratio_bound"]) - float(res["ratio_bound"])),
            "worst_eff_abs_diff": abs(float(cert["worst_efficiency_lower"]) - float(res["worst_efficiency_lower"])),
        }
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    passed = (
        res["reason"] == "certified"
        and float(res["ratio_bound"]) >= 1.0 - TOL
        and (cpu_recheck is None or cpu_recheck["ratio_bound"] >= 1.0 - TOL)
    )
    return {
        **spec,
        "status": "PASS" if passed else "FAIL",
        "wall_seconds": elapsed,
        "iterations": int(res["iterations"]),
        "reason": str(res["reason"]),
        "ratio_bound": float(res["ratio_bound"]),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "support_size": support_size,
        "max_memory_allocated": peak_vram,
        "max_memory_mib": peak_vram / MIB,
        "peak_rss_bytes": int(rss_kb) * 1024,
        "cpu_recheck": cpu_recheck,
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
    print(
        f"[{spec['id']}] {row['status']} wall={row.get('wall_seconds', 0):.2f}s "
        f"iters={row.get('iterations', '-')} reason={row.get('reason', '-')} "
        f"ratio={row.get('ratio_bound', 0):.7f} eff={row.get('worst_efficiency_lower', 0):.7f} "
        f"supp={row.get('support_size', '-')} vram={row.get('max_memory_mib', 0):.2f}MiB",
        flush=True,
    )
    return row


def _specs() -> list[dict]:
    rows = []
    for crit in ("D", "A"):
        for m in (100_001, 1_000_001):
            rows.append({
                "id": f"cuda:exp_decay:{crit}:m{m}",
                "device": "cuda",
                "family": "exp_decay",
                "criterion": crit,
                "K": 60,
                "m": m,
                "p": 2,
                "tol": TOL,
                "cap_seconds": CAP_SECONDS,
            })
    for m in (4_000, 100_000):
        rows.append({
            "id": f"cuda:random:D:K200:m{m}",
            "device": "cuda",
            "family": "random",
            "criterion": "D",
            "K": 200,
            "m": m,
            "p": 2,
            "seed": 0,
            "tol": TOL,
            "cap_seconds": CAP_SECONDS,
        })
    for crit in ("D", "A"):
        rows.append({
            "id": f"cpu1t:exp_decay:{crit}:m100001",
            "device": "cpu",
            "family": "exp_decay",
            "criterion": crit,
            "K": 60,
            "m": 100_001,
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
    gpu_mem = (
        int(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else 0
    )
    return {
        "issue": 2003,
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
    ap.add_argument("--library-sha", type=str, default="4c9fb316e2f17324cc667d2a78c3aa0d19643199")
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
