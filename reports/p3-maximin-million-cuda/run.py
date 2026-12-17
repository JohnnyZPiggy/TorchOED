"""P3 / P5 GPU benchmark: active-set maximin on CUDA at m = 1e6 after budget fix (#2038)."""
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
REF_CAP_SECONDS = 600


def _exp_decay_F(m: int, K: int = 60) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, K, dtype=torch.float64)[:, None]
    e = torch.exp(-b * x[None, :])
    return torch.stack((e, -x[None, :] * e), dim=-1)


def _run_worker(spec: dict) -> dict:
    dev = torch.device(spec["device"])
    if dev.type == "cpu":
        torch.set_num_threads(1)
    F_cpu = _exp_decay_F(spec["m"], spec["K"])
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
    gpu_recheck = None
    cpu_recheck = None
    if spec["m"] >= 1_000_000:
        cuda_dev = torch.device("cuda")
        F_gpu = F if dev.type == "cuda" else F_cpu.to(cuda_dev)
        w_gpu = w_cpu.to(device=cuda_dev, dtype=torch.float64)
        lam_gpu = lam_cpu.to(device=cuda_dev, dtype=torch.float64)
        torch.cuda.synchronize(cuda_dev)
        cert = maximin_certificate(F_gpu, w_gpu, spec["criterion"], lam=lam_gpu)
        torch.cuda.synchronize(cuda_dev)
        gpu_recheck = {
            "ratio_bound": float(cert["ratio_bound"]),
            "worst_efficiency_lower": float(cert["worst_efficiency_lower"]),
            "ratio_bound_abs_diff": abs(float(cert["ratio_bound"]) - float(res["ratio_bound"])),
            "worst_eff_abs_diff": abs(float(cert["worst_efficiency_lower"]) - float(res["worst_efficiency_lower"])),
        }
    else:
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
    recheck = gpu_recheck if gpu_recheck is not None else cpu_recheck
    passed = (
        res["reason"] == "certified"
        and float(res["ratio_bound"]) >= 1.0 - TOL
        and (recheck is None or recheck["ratio_bound"] >= 1.0 - TOL)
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
        "gpu_recheck": gpu_recheck,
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
    recheck = row.get("gpu_recheck") or row.get("cpu_recheck") or {}
    dr = recheck.get("ratio_bound_abs_diff", float("nan"))
    print(
        f"[{spec['id']}] {row['status']} wall={row.get('wall_seconds', 0):.2f}s "
        f"iters={row.get('iterations', '-')} reason={row.get('reason', '-')} "
        f"ratio={row.get('ratio_bound', 0):.7f} eff={row.get('worst_efficiency_lower', 0):.7f} "
        f"supp={row.get('support_size', '-')} vram={row.get('max_memory_mib', 0):.2f}MiB "
        f"dratio={dr:.2e}",
        flush=True,
    )
    return row


def _specs() -> list[dict]:
    rows = []
    for crit in ("D", "A"):
        rows.append({
            "id": f"cuda:exp_decay:{crit}:m1000001",
            "device": "cuda",
            "family": "exp_decay",
            "criterion": crit,
            "K": 60,
            "m": 1_000_001,
            "p": 2,
            "tol": TOL,
            "cap_seconds": CAP_SECONDS,
        })
    for crit in ("D", "A"):
        rows.append({
            "id": f"cpu1t:exp_decay:{crit}:m1000001",
            "device": "cpu",
            "family": "exp_decay",
            "criterion": crit,
            "K": 60,
            "m": 1_000_001,
            "p": 2,
            "tol": TOL,
            "cap_seconds": CAP_SECONDS,
        })
    rows.append({
        "id": "cuda:exp_decay:D:m100001",
        "device": "cuda",
        "family": "exp_decay",
        "criterion": "D",
        "K": 60,
        "m": 100_001,
        "p": 2,
        "tol": TOL,
        "cap_seconds": REF_CAP_SECONDS,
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
        "issue": 2038,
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
        "ref_cap_seconds": REF_CAP_SECONDS,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-json", type=str, default=None)
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results.json"))
    ap.add_argument("--library-sha", type=str, default="bdfca93b5ba01c1359dd613524c0913a44698efc")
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
