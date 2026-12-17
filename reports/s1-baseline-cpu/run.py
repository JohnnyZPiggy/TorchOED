"""Phase S S1 / RQ3 same-host CPU baseline on frozen S1 cases (Issue #2086)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAP_SECONDS = 300.0
TOL = 1e-6


def _peak_rss_mib() -> float:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
        return float("nan")
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (rss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (rss / 1024.0)


def _run_worker(case_id: str, criterion: str, method: str) -> dict:
    sys.path.insert(0, str(ROOT))
    import torch
    from benchmarks.s1.cases import load_case
    from torchoed import approximate_design, maximin_design

    torch.set_num_threads(1)
    F = load_case(case_id)
    t0 = time.perf_counter()
    if case_id.startswith("S1-A"):
        res = approximate_design(F, criterion, method=method, tol=TOL)
        cert = float(res["efficiency_bound"])
    else:
        res = maximin_design(F, criterion, method=method)
        cert = float(res["ratio_bound"])
    wall = time.perf_counter() - t0
    iters = int(res.get("iterations", 0))
    reason = str(res.get("reason", ""))
    return {
        "case": case_id,
        "criterion": criterion,
        "method": method,
        "wall_s": round(wall, 3),
        "iterations": iters,
        "certificate": cert,
        "reason": reason,
        "status": "PASS" if cert >= 1.0 - TOL else "FAIL",
        "peak_rss_mib": round(_peak_rss_mib(), 1),
    }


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


def _run_row_subprocess(case_id: str, criterion: str, method: str) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        case_id,
        criterion,
        method,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=CAP_SECONDS, check=True)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("ROW_JSON:"):
                return json.loads(line[len("ROW_JSON:"):])
        raise RuntimeError(f"Missing ROW_JSON in output: {proc.stdout}\n{proc.stderr}")
    except subprocess.TimeoutExpired:
        return {
            "case": case_id,
            "criterion": criterion,
            "method": method,
            "wall_s": round(time.perf_counter() - t0, 3),
            "iterations": None,
            "certificate": None,
            "reason": "timeout",
            "status": "CAP",
            "peak_rss_mib": None,
        }


def _write_summary(data: dict, out_path: Path) -> None:
    lines = [
        "# Phase S S1 / RQ3: Same-Host CPU Baseline on Frozen S1 Cases (Issue #2086)",
        "",
        f"- **CPU:** {data['cpu']} ({data['cores']} logical cores; 1 thread per row)",
        f"- **Python / PyTorch:** {data['python']} / {data['torch']}",
        f"- **Library SHA:** `{data['library_sha']}`",
        f"- **Total wall time:** {data['total_wall_s']:.2f} s",
        "",
        "| Case | Criterion | Method | Wall (s) | Iters | Certificate | Reason | Status | Peak RSS (MiB) |",
        "|---|---|---|---:|---:|---:|---|---|---:|",
    ]
    for r in data["rows"]:
        it = "-" if r["iterations"] is None else str(r["iterations"])
        cert = "-" if r["certificate"] is None else f"{r['certificate']:.8f}"
        rss = "-" if r["peak_rss_mib"] is None else f"{r['peak_rss_mib']:.1f}"
        lines.append(
            f"| {r['case']} | {r['criterion']} | {r['method']} | {r['wall_s']:.3f} | "
            f"{it} | {cert} | {r['reason']} | {r['status']} | {rss} |"
        )

    def _fastest(cid: str, crit: str) -> str:
        cands = [r for r in data["rows"] if r["case"] == cid and r["criterion"] == crit and r["status"] == "PASS"]
        if not cands:
            return "none"
        best = min(cands, key=lambda x: x["wall_s"])
        return f"`{best['method']}` ({best['wall_s']:.3f} s)"

    def _row_time(cid: str, crit: str, meth: str) -> str:
        for r in data["rows"]:
            if r["case"] == cid and r["criterion"] == crit and r["method"] == meth and r["status"] == "PASS":
                return f"{r['wall_s']:.3f} s"
        return "not certified"

    non_pass = [f"{r['case']}/{r['criterion']}/{r['method']} ({r['status']})" for r in data["rows"] if r["status"] != "PASS"]
    non_pass_txt = "None" if not non_pass else ", ".join(non_pass)
    lines.extend([
        "",
        "## Summary",
        "",
        f"At m = 10^6 (`S1-A3`), the fastest certified method is {_fastest('S1-A3', 'D')} for D and {_fastest('S1-A3', 'A')} for A. "
        f"On `S1-M2` (m = 1,000,001), `interior` took {_row_time('S1-M2', 'D', 'interior')} for D and {_row_time('S1-M2', 'A', 'interior')} for A. "
        f"Non-PASS rows: {non_pass_txt}.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("CASE", "CRIT", "METHOD"))
    args = parser.parse_args()
    if args.worker:
        rec = _run_worker(*args.worker)
        print("ROW_JSON:" + json.dumps(rec))
        return

    import torch
    lib_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    t0 = time.perf_counter()
    rows = []
    for cid, crit, meth in _rows_spec():
        if cid == "S1-A3" and meth == "multiplicative":
            rec = {
                "case": cid,
                "criterion": crit,
                "method": meth,
                "wall_s": 0.0,
                "iterations": None,
                "certificate": None,
                "reason": "dropped (30-min budget)",
                "status": "DROPPED",
                "peak_rss_mib": None,
            }
        else:
            rec = _run_row_subprocess(cid, crit, meth)
        rows.append(rec)
        print(f"{cid} {crit} {meth}: {rec['status']} {rec['wall_s']}s cert={rec['certificate']}", flush=True)
    total_wall = time.perf_counter() - t0
    data = {
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "library_sha": lib_sha,
        "threads": 1,
        "cap_seconds": CAP_SECONDS,
        "total_wall_s": round(total_wall, 3),
        "rows": rows,
    }
    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _write_summary(data, out_dir / "summary.md")
    print(f"All {len(rows)} rows finished in {total_wall:.2f}s.")


if __name__ == "__main__":
    main()
