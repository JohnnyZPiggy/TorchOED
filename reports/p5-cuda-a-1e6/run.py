"""P5 / P11 GPU benchmark: A-optimal approximate design at 10^6 on CUDA and float32 A search (#1945)."""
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


def _a_cert_float64(F: torch.Tensor, w: torch.Tensor) -> dict[str, float]:
    w64 = w.detach().to(device=F.device, dtype=torch.float64)
    w64 = w64 / w64.sum()
    M = F.T @ (w64[:, None] * F)
    Minv = torch.linalg.inv(M)
    Minv2 = Minv @ Minv
    tr_inv = float(torch.trace(Minv).item())
    # Chunked max_i f_i^T M^{-2} f_i to keep VRAM tiny at m=1e6.
    d_max = 0.0
    for start in range(0, F.shape[0], 65536):
        Fc = F[start:start + 65536]
        val = float(((Fc @ Minv2) * Fc).sum(dim=1).max().item())
        if val > d_max:
            d_max = val
    return {"trace_inv": tr_inv, "d_max": d_max, "a_efficiency_bound": tr_inv / d_max}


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
    kw = {"method": spec["method"]}
    if spec.get("gram") is not None:
        kw["gram"] = spec["gram"]
    t0 = time.perf_counter()
    res = approximate_design(F, "A", **kw)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    cert = _a_cert_float64(F, res["weights"])
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        **spec,
        "status": "PASS",
        "seconds": elapsed,
        "iterations": int(res.get("iterations", -1)),
        "converged": bool(res.get("converged", False)),
        "solver_bound": float(res.get("efficiency_bound", float("nan"))),
        "float64_cert": cert,
        "max_memory_allocated": peak_vram,
        "peak_rss_bytes": int(rss_kb) * 1024,
    }


def _gpu_vram_mb() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return out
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
            print(f"[{spec['id']}] TIMEOUT > {cap}s", flush=True)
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
    print(f"[{spec['id']}] PASS {row['seconds']:.2f}s it={row['iterations']} f64_eff={row['float64_cert']['a_efficiency_bound']:.6f}", flush=True)
    return row


def _specs() -> list[dict]:
    return [
        # Row 2 + same-host 1e5 CUDA/CPU pairs
        {"id": "cuda:A:away:1e5", "group": "row1_samehost", "device": "cuda", "method": "away", "m": 100_000, "gram": None, "cap_seconds": 300},
        {"id": "cpu:A:away:1e5", "group": "row1_samehost", "device": "cpu", "method": "away", "m": 100_000, "gram": None, "cap_seconds": 300},
        {"id": "cuda:A:multiplicative:f64:1e5", "group": "row2_f32", "device": "cuda", "method": "multiplicative", "m": 100_000, "gram": "float64", "cap_seconds": 600},
        {"id": "cuda:A:multiplicative:f32:1e5", "group": "row2_f32", "device": "cuda", "method": "multiplicative", "m": 100_000, "gram": "float32", "cap_seconds": 600},
        {"id": "cpu:A:multiplicative:1e5", "group": "row1_samehost", "device": "cpu", "method": "multiplicative", "m": 100_000, "gram": None, "cap_seconds": 300},
        # Row 1 & Row 2 at m = 1e6 on CUDA (cap 600s each)
        {"id": "cuda:A:away:1e6", "group": "row1_1e6", "device": "cuda", "method": "away", "m": 1_000_000, "gram": None, "cap_seconds": 600},
        {"id": "cuda:A:multiplicative:f64:1e6", "group": "row1_row2_1e6", "device": "cuda", "method": "multiplicative", "m": 1_000_000, "gram": "float64", "cap_seconds": 600},
        {"id": "cuda:A:multiplicative:f32:1e6", "group": "row2_f32", "device": "cuda", "method": "multiplicative", "m": 1_000_000, "gram": "float32", "cap_seconds": 600},
        {"id": "cuda:A:mirror:1e6", "group": "row1_1e6", "device": "cuda", "method": "mirror", "m": 1_000_000, "gram": None, "cap_seconds": 600},
        {"id": "cuda:A:pdhg:1e6", "group": "row1_1e6", "device": "cuda", "method": "pdhg", "m": 1_000_000, "gram": None, "cap_seconds": 600},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-json", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(ROOT / "results.json"))
    parser.add_argument("--sha", type=str, default="6b06838298cc060d4c8d260144b2748860dbdf64")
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
            },
            "row3": {"status": "NOT_RUN", "reason": "#1944 had no ENGINEER_HANDOFF at CLAIM time"},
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
