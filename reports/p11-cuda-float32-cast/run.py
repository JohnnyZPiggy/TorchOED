"""P11 / P5 GPU benchmark: float32 cast-once D/A search on CUDA at 1e5/1e6, tol=1e-6 (#1969)."""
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

from torchoed import approximate_design

ROOT = Path(__file__).resolve().parent
P = 10
SEED = 0
TOL = 1e-6
MAX_ITER = 100_000
MIB = float(1 << 20)


def _cert_float64(F: torch.Tensor, w: torch.Tensor, criterion: str) -> dict[str, float]:
    w64 = w.detach().to(device=F.device, dtype=torch.float64)
    w64 = w64 / w64.sum()
    M = F.T @ (w64[:, None] * F)
    Minv = torch.linalg.inv(M)
    if criterion == "D":
        d_max = 0.0
        for start in range(0, F.shape[0], 65536):
            Fc = F[start:start + 65536]
            val = float(((Fc @ Minv) * Fc).sum(dim=1).max().item())
            if val > d_max:
                d_max = val
        return {"d_max": d_max, "efficiency_bound": float(F.shape[1]) / d_max}
    Minv2 = Minv @ Minv
    tr_inv = float(torch.trace(Minv).item())
    d_max = 0.0
    for start in range(0, F.shape[0], 65536):
        Fc = F[start:start + 65536]
        val = float(((Fc @ Minv2) * Fc).sum(dim=1).max().item())
        if val > d_max:
            d_max = val
    return {"trace_inv": tr_inv, "d_max": d_max, "efficiency_bound": tr_inv / d_max}


def _run_worker(spec: dict) -> dict:
    dev = torch.device(spec["device"])
    if dev.type == "cpu":
        torch.set_num_threads(1)
    g = torch.Generator().manual_seed(SEED)
    F = torch.randn((spec["m"], P), generator=g, dtype=torch.float64)
    if dev.type == "cuda":
        F = F.to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    try:
        res = approximate_design(
            F, spec["criterion"], method=spec["method"], gram=spec["gram"],
            tol=TOL, max_iter=MAX_ITER,
        )
    except ValueError as exc:
        return {**spec, "status": "NOT_RUN", "reason": str(exc), "seconds": time.perf_counter() - t0}
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    cert = _cert_float64(F, res["weights"], spec["criterion"])
    iters = int(res["iterations"])
    passed = iters < MAX_ITER and cert["efficiency_bound"] >= 1.0 - TOL
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        **spec,
        "status": "PASS" if passed else "FAIL",
        "seconds": elapsed,
        "iterations": iters,
        "solver_bound": float(res["efficiency_bound"]),
        "float64_cert": cert,
        "max_memory_allocated": peak_vram,
        "max_memory_mib": peak_vram / MIB,
        "peak_rss_bytes": int(rss_kb) * 1024,
    }


def _gpu_vram_mb() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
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
            return {**spec, "status": "NOT_RUN", "reason": f"timeout > {cap}s", "seconds": elapsed}
        if now - last_log >= 60.0:
            rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            print(f"[{spec['id']}] elapsed={elapsed:.0f}s vram_mb=({_gpu_vram_mb()}) rss_kb={rss}", flush=True)
            last_log = now
        time.sleep(1.0)
    out, err = proc.communicate()
    if proc.returncode != 0:
        print(f"[{spec['id']}] FAIL rc={proc.returncode}: {err[-400:]}", flush=True)
        return {**spec, "status": "FAIL", "returncode": proc.returncode, "stderr": err[-1000:]}
    row = json.loads(out.strip().splitlines()[-1])
    if row["status"] in ("PASS", "FAIL"):
        print(
            f"[{spec['id']}] {row['status']} {row['seconds']:.2f}s it={row['iterations']} "
            f"f64_eff={row['float64_cert']['efficiency_bound']:.7f} vram={row['max_memory_mib']:.2f}MiB",
            flush=True,
        )
    else:
        print(f"[{spec['id']}] {row['status']} ({row.get('reason', '')})", flush=True)
    return row


def _specs() -> list[dict]:
    rows = []
    for m in (100_000, 1_000_000):
        tag = "1e5" if m == 100_000 else "1e6"
        for crit in ("D", "A"):
            for method in ("multiplicative", "away"):
                for gram in ("float64", "float32"):
                    g = "f64" if gram == "float64" else "f32"
                    rows.append({
                        "id": f"cuda:{crit}:{method}:{g}:{tag}",
                        "device": "cuda", "criterion": crit, "method": method,
                        "gram": gram, "m": m, "tol": TOL, "max_iter": MAX_ITER, "cap_seconds": 600,
                    })
    for gram in ("float64", "float32"):
        g = "f64" if gram == "float64" else "f32"
        rows.append({
            "id": f"cpu:D:multiplicative:{g}:1e5",
            "device": "cpu", "criterion": "D", "method": "multiplicative",
            "gram": gram, "m": 100_000, "tol": TOL, "max_iter": MAX_ITER, "cap_seconds": 300,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-json", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(ROOT / "results.json"))
    parser.add_argument("--sha", type=str, default="f5eb23ea0200b697137eb4348dc4d4e7ce6f52e5")
    parser.add_argument("--only", type=str, default=None)
    opts = parser.parse_args()
    if opts.worker_json is not None:
        print(json.dumps(_run_worker(json.loads(opts.worker_json))))
        return
    driver = "n/a"
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip()
    except Exception:
        pass
    out_path = Path(opts.out)
    if out_path.exists() and opts.only:
        out = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        out = {
            "environment": {
                "library_sha": opts.sha,
                "gpu": driver,
                "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cpu": platform.processor() or platform.machine(),
                "cpu_count": os.cpu_count(),
                "seed": SEED,
                "p": P,
                "tol": TOL,
                "max_iter": MAX_ITER,
            },
            "rows": [],
        }
    wanted = set(opts.only.split(",")) if opts.only else None
    t_all = time.perf_counter()
    for spec in _specs():
        if wanted is not None and spec["id"] not in wanted:
            continue
        row = _run_subprocess(spec)
        out["rows"] = [r for r in out["rows"] if r["id"] != spec["id"]] + [row]
        out["environment"]["wall_seconds"] = out["environment"].get("wall_seconds", 0.0) + (time.perf_counter() - t_all)
        t_all = time.perf_counter()
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"BATCH DONE -> {out_path} ({len(out['rows'])} rows)", flush=True)


if __name__ == "__main__":
    main()
