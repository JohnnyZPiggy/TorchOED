"""Phase S RQ3 / S1 / P5 / P11: frozen S1 baseline on CUDA + float32 scan verdict (#2089)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

CAP_SECONDS = 600.0
TOL = 1e-6
MIB = float(1 << 20)


def _rows_spec() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for cid in ("S1-A1", "S1-A2", "S1-A3"):
        for crit in ("D", "A"):
            for meth in ("pairwise", "away", "multiplicative"):
                rows.append((cid, crit, meth))
    for cid in ("S1-M1", "S1-M2"):
        for crit in ("D", "A"):
            rows.append((cid, crit, "interior"))
    return rows


def _peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (rss / MIB) if sys.platform == "darwin" else (rss / 1024.0)


def _run_s1_worker(spec: dict) -> dict:
    sys.path.insert(0, str(Path(spec["repo_path"]) / "src"))
    sys.path.insert(0, spec["s1_path"])
    import torch
    from benchmarks.s1.cases import load_case
    from torchoed import approximate_design, maximin_design

    dev = torch.device(spec["device"])
    is_cuda = dev.type == "cuda"
    if not is_cuda:
        torch.set_num_threads(1)
    F = load_case(spec["case"])
    if is_cuda:
        F = F.to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    if spec["case"].startswith("S1-A"):
        res = approximate_design(F, spec["criterion"], method=spec["method"], tol=TOL)
        cert = float(res["efficiency_bound"])
    else:
        res = maximin_design(F, spec["criterion"], method=spec["method"])
        cert = float(res["ratio_bound"])
    if is_cuda:
        torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    iters = int(res.get("iterations", 0))
    reason = str(res.get("reason", ""))
    peak_vram_mib = (int(torch.cuda.max_memory_allocated(dev)) / MIB) if is_cuda else 0.0
    return {
        "case": spec["case"],
        "criterion": spec["criterion"],
        "method": spec["method"],
        "device": spec["device"],
        "wall_s": round(wall, 3),
        "iterations": iters,
        "certificate": cert,
        "reason": reason,
        "status": "PASS" if cert >= 1.0 - TOL else "FAIL",
        "peak_rss_mib": round(_peak_rss_mib(), 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
    }


def _install_timers(is_cuda: bool, dev, maximin_mod, ip_mod):
    stats = {
        name: {
            "seconds": 0.0,
            "calls": 0,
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
    scan_candidates: list[int] = []
    depth = {"locals": 0}
    originals = [
        (maximin_mod, "_maximin_locals", maximin_mod._maximin_locals),
        (maximin_mod, "_maximin_interior", maximin_mod._maximin_interior),
        (ip_mod, "_maximin_evaluate", ip_mod._maximin_evaluate),
        (maximin_mod, "approximate_design", maximin_mod.approximate_design),
    ]
    import torch

    def _make_wrapper(name: str, fn):
        def _wrapped(*args, **kwargs):
            rec = stats[name]
            in_locals = depth["locals"] > 0
            if name == "_maximin_locals":
                depth["locals"] += 1
            if is_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            try:
                out = fn(*args, **kwargs)
                if name == "_maximin_evaluate" and isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
                    if "scan_candidates" in out[1]:
                        scan_candidates.append(int(out[1]["scan_candidates"]))
                return out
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

    return stats, scan_candidates, _restore


def _run_variant_worker(spec: dict) -> dict:
    sys.path.insert(0, str(Path(spec["repo_path"]) / "src"))
    sys.path.insert(0, spec["s1_path"])
    import torch
    from benchmarks.s1.cases import load_case
    from torchoed import maximin_design
    import torchoed.solvers.interior_point as ip_mod
    import torchoed.solvers.maximin as maximin_mod

    dev = torch.device(spec["device"])
    is_cuda = dev.type == "cuda"
    if not is_cuda:
        torch.set_num_threads(1)
    F = load_case("S1-M2")
    if is_cuda:
        F = F.to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    stats, scan_candidates, restore = _install_timers(is_cuda, dev, maximin_mod, ip_mod)
    t0 = time.perf_counter()
    try:
        kwargs = {"method": "interior", "tol": TOL}
        if spec["scan"] is not None:
            kwargs["scan"] = spec["scan"]
        res = maximin_design(F, spec["criterion"], **kwargs)
    finally:
        restore()
    if is_cuda:
        torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    peak_vram_mib = (int(torch.cuda.max_memory_allocated(dev)) / MIB) if is_cuda else 0.0

    loc_s = stats["_maximin_locals"]["seconds"]
    int_s = stats["_maximin_interior"]["seconds"] - stats["_maximin_interior"]["nested_in_locals_seconds"]
    eval_s = stats["_maximin_evaluate"]["seconds"] - stats["_maximin_evaluate"]["nested_in_locals_seconds"]
    other_s = wall - (loc_s + int_s + eval_s)
    passed = str(res["reason"]) == "certified" and float(res["ratio_bound"]) >= 1.0 - TOL
    return {
        "variant": spec["variant"],
        "criterion": spec["criterion"],
        "device": spec["device"],
        "scan": spec["scan"] or "float64",
        "status": "PASS" if passed else "FAIL",
        "wall_s": round(wall, 3),
        "iterations": int(res["iterations"]),
        "reason": str(res["reason"]),
        "ratio_bound": float(res["ratio_bound"]),
        "scan_candidates": scan_candidates,
        "peak_rss_mib": round(_peak_rss_mib(), 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "phases": {
            "_maximin_locals": round(loc_s, 3),
            "_maximin_interior": round(int_s, 3),
            "_maximin_evaluate": round(eval_s, 3),
            "other": round(other_s, 3),
        },
    }


def _run_subprocess(mode: str, spec: dict, cap: float = CAP_SECONDS) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), f"--worker-{mode}", json.dumps(spec)]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=cap)
        for line in proc.stdout.splitlines():
            if line.startswith("ROW_JSON:"):
                return json.loads(line[len("ROW_JSON:"):])
        err = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout).strip() else f"rc={proc.returncode}"
        return {**spec, "wall_s": round(time.perf_counter() - t0, 3), "status": "FAIL", "reason": err}
    except subprocess.TimeoutExpired:
        return {**spec, "wall_s": round(time.perf_counter() - t0, 3), "status": "CAP", "reason": "timeout"}


def _gpu_info() -> dict:
    import torch
    info = {
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "cuda_version": torch.version.cuda or "none",
        "driver": "n/a",
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
    }
    try:
        info["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=5
        ).strip()
    except Exception:
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-s1", type=str)
    parser.add_argument("--worker-variant", type=str)
    parser.add_argument("--repo-2087", type=str, default="/content/torchoed-2087")
    parser.add_argument("--repo-base", type=str, default="/content/torchoed-base")
    parser.add_argument("--s1-path", type=str, default="/content/torchoed-s1")
    parser.add_argument("--out-dir", type=str, default="/content/out-2089")
    args = parser.parse_args()

    if args.worker_s1:
        print("ROW_JSON:" + json.dumps(_run_s1_worker(json.loads(args.worker_s1))))
        return
    if args.worker_variant:
        print("ROW_JSON:" + json.dumps(_run_variant_worker(json.loads(args.worker_variant))))
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _gpu_info()
    sha_2087 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo_2087, text=True).strip()
    sha_base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo_base, text=True).strip()
    sha_s1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.s1_path, text=True).strip()

    # 1. CUDA tests first
    print("=== Step 1: CUDA tests ===", flush=True)
    p_test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_maximin_cpu_subsolve.py", "tests/test_maximin_float32_scan.py"],
        cwd=args.repo_2087,
        env={**os.environ, "PYTHONPATH": str(Path(args.repo_2087) / "src")},
        capture_output=True,
        text=True,
    )
    print(p_test.stdout, p_test.stderr, flush=True)
    cuda_tests = {
        "returncode": p_test.returncode,
        "status": "PASS" if p_test.returncode == 0 else "FAIL",
        "output": (p_test.stdout + "\n" + p_test.stderr).strip(),
    }

    # 2. Verify frozen S1 cases
    print("=== Step 2a: S1 cases --check ===", flush=True)
    p_chk = subprocess.run(
        [sys.executable, "benchmarks/s1/cases.py", "--check"],
        cwd=args.s1_path,
        capture_output=True,
        text=True,
    )
    print(p_chk.stdout, p_chk.stderr, flush=True)
    if p_chk.returncode != 0:
        raise RuntimeError("benchmarks/s1/cases.py --check failed")

    # 2b. Frozen S1 22 rows on CUDA and CPU
    print("=== Step 2b: S1 22 rows (CUDA & CPU) ===", flush=True)
    s1_rows = []
    for dev in ("cuda", "cpu"):
        for cid, crit, meth in _rows_spec():
            spec = {
                "case": cid,
                "criterion": crit,
                "method": meth,
                "device": dev,
                "repo_path": args.repo_2087,
                "s1_path": args.s1_path,
            }
            rec = _run_subprocess("s1", spec)
            s1_rows.append(rec)
            print(f"S1 {dev} {cid} {crit} {meth}: {rec['status']} {rec['wall_s']}s cert={rec.get('certificate')}", flush=True)

    # 3. Maximin variants on S1-M2 (a, b, c) x (D, A) x (cuda, cpu)
    print("=== Step 3: Maximin variants on S1-M2 ===", flush=True)
    variant_rows = []
    variants = [
        ("a_base_f64", args.repo_base, None),
        ("b_2087_f64", args.repo_2087, "float64"),
        ("c_2087_f32", args.repo_2087, "float32"),
    ]
    for dev in ("cuda", "cpu"):
        for crit in ("D", "A"):
            for vname, rpath, scan in variants:
                spec = {
                    "variant": vname,
                    "criterion": crit,
                    "device": dev,
                    "scan": scan,
                    "repo_path": rpath,
                    "s1_path": args.s1_path,
                }
                rec = _run_subprocess("variant", spec)
                variant_rows.append(rec)
                print(f"VAR {dev} {crit} {vname}: {rec['status']} {rec['wall_s']}s phases={rec.get('phases')} cands={rec.get('scan_candidates')}", flush=True)

    results = {
        "env": env,
        "sha_2087": sha_2087,
        "sha_base": sha_base,
        "sha_s1": sha_s1,
        "cuda_tests": cuda_tests,
        "s1_rows": s1_rows,
        "variant_rows": variant_rows,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("DONE. Wrote results.json", flush=True)


if __name__ == "__main__":
    main()
