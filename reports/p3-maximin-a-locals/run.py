"""Compare approximate_design methods on maximin A (and reference D) local solves (#2084)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from torchoed import approximate_design

METHODS = ("pairwise", "away", "multiplicative", "mirror", "pdhg")
SCENARIOS = (0, 15, 30, 45, 59)
K = 60
TOL = 1e-9
MAX_ITER = 100_000
CAP_SECONDS = 120.0
TOTAL_CAP_SECONDS = 28 * 60.0


def _exp_decay_scenario(m: int, j: int, k: int = K) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, k, dtype=torch.float64)[j]
    e = torch.exp(-b * x)
    return torch.stack((e, -x * e), dim=-1)


def _run_worker(m: int, j: int, criterion: str, method: str) -> dict:
    torch.set_num_threads(1)
    # Warm-up at m = 1_001 (excluded from timing)
    w_x = _exp_decay_scenario(1_001, j)
    approximate_design(w_x, criterion, tol=TOL, max_iter=min(MAX_ITER, 2_000), method=method, gram="float64")

    x = _exp_decay_scenario(m, j)
    t0 = time.perf_counter()
    res = approximate_design(x, criterion, tol=TOL, max_iter=MAX_ITER, method=method, gram="float64")
    elapsed = time.perf_counter() - t0
    eff = float(res["efficiency_bound"])
    val = float(res["value"])
    supp = int((res["weights"] > 1e-9).sum().item())
    return {
        "m": m,
        "j": j,
        "criterion": criterion,
        "method": method,
        "status": "OK",
        "seconds": elapsed,
        "iterations": int(res["iterations"]),
        "value": val,
        "efficiency_bound": eff,
        "certified": eff >= 1.0 - TOL,
        "support_size": supp,
    }


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _format_summary(header: dict, rows: list[dict], wall_s: float) -> str:
    lines = [
        "# P3 Maximin A Local-Solve Method Comparison (#2084)",
        "",
        f"- **CPU:** {header['cpu_model']} (threads: {header['threads']})",
        f"- **Python / PyTorch:** {header['python_version']} / {header['torch_version']}",
        f"- **Library SHA:** `{header['library_sha']}`",
        f"- **Wall time:** {wall_s:.1f} s",
        "",
        "## Results (all cells)",
        "",
        "| m | crit | j | method | seconds | iters | eff_bound | >= 1-1e-9 | supp | rel_diff_vs_pw |",
        "|---:|:---:|---:|:---|---:|---:|---:|:---:|---:|---:|",
    ]
    for r in rows:
        if r["status"] != "OK":
            lines.append(
                f"| {r['m']} | {r['criterion']} | {r['j']} | {r['method']} | {r['status']} | - | - | no | - | - |"
            )
        else:
            rd = f"{r['rel_value_diff']:.2e}" if r.get("rel_value_diff") is not None else "-"
            lines.append(
                f"| {r['m']} | {r['criterion']} | {r['j']} | {r['method']} | "
                f"{r['seconds']:.3f} | {r['iterations']} | {r['efficiency_bound']:.12f} | "
                f"{'yes' if r['certified'] else 'no'} | {r['support_size']} | {rd} |"
            )

    # Aggregate A at m = 1_000_001
    a_1m = [r for r in rows if r["criterion"] == "A" and r["m"] == 1_000_001]
    a_all = [r for r in rows if r["criterion"] == "A"]
    pw_1m = sum(r["seconds"] for r in a_1m if r["method"] == "pairwise" and r["status"] == "OK")

    lines += ["", "## A Totals at m = 1 000 001 (5 scenarios)", ""]
    lines += ["| method | all_A_certified | total_s_1M | ratio_vs_pairwise |", "|:---|:---:|---:|---:|"]
    best_method = None
    best_time = None
    for mth in METHODS:
        sub_all = [r for r in a_all if r["method"] == mth]
        sub_1m = [r for r in a_1m if r["method"] == mth]
        all_cert = len(sub_all) == 10 and all(r["status"] == "OK" and r["certified"] for r in sub_all)
        ok_1m = all(r["status"] == "OK" for r in sub_1m) and len(sub_1m) == 5
        tot = sum(r["seconds"] for r in sub_1m if r["status"] == "OK")
        ratio = (tot / pw_1m) if (ok_1m and pw_1m > 0) else None
        tot_str = f"{tot:.3f}" if ok_1m else "CAP"
        rat_str = f"{ratio:.3f}x" if ratio is not None else "-"
        lines.append(f"| {mth} | {'yes' if all_cert else 'no'} | {tot_str} | {rat_str} |")
        if all_cert and ok_1m and (best_time is None or tot < best_time):
            best_time = tot
            best_method = mth

    lines += ["", "## Summary", ""]
    if best_method is None:
        lines.append("No method reached `efficiency_bound >= 1 - 1e-9` on all 10 A cells within the 120 s per-call cap.")
    elif best_method == "pairwise":
        lines.append(
            f"`pairwise` is the fastest method that reaches `efficiency_bound >= 1 - 1e-9` on all 10 A cells "
            f"({pw_1m:.3f} s total across the 5 scenarios at m = 1 000 001); no other method is faster at equal certificate."
        )
    else:
        rel = best_time / pw_1m if pw_1m > 0 else float("nan")
        lines.append(
            f"`{best_method}` reaches `efficiency_bound >= 1 - 1e-9` on all 10 A cells in {best_time:.3f} s "
            f"at m = 1 000 001 ({rel:.3f}x of `pairwise`'s {pw_1m:.3f} s)."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    if len(sys.argv) == 6 and sys.argv[1] == "--worker":
        out = _run_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
        print(json.dumps(out))
        return

    out_dir = Path(__file__).resolve().parent
    header = {
        "cpu_model": _cpu_model(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "library_sha": _git_sha(),
        "threads": 1,
        "cap_seconds_per_call": CAP_SECONDS,
    }

    # Prioritize m=1_000_001 A core methods first so the primary table completes within 30 min.
    plan = []
    for mth_group in (("pairwise", "away", "multiplicative"), ("mirror", "pdhg")):
        for m, crit in ((1_000_001, "A"), (1_000_001, "D"), (100_001, "A")):
            for j in SCENARIOS:
                for method in mth_group:
                    plan.append((m, crit, j, method))

    rows: list[dict] = []
    pw_vals: dict[tuple[int, str, int], float] = {}
    t_start = time.perf_counter()

    for m, crit, j, method in plan:
        if time.perf_counter() - t_start > TOTAL_CAP_SECONDS:
            rows.append({
                "m": m, "j": j, "criterion": crit, "method": method,
                "status": "DROPPED_TOTAL_CAP", "seconds": None, "iterations": None,
                "value": None, "efficiency_bound": None, "certified": False, "support_size": None,
                "rel_value_diff": None,
            })
            continue
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(m), str(j), crit, method],
                capture_output=True, text=True, timeout=CAP_SECONDS, check=True,
            )
            rec = json.loads(proc.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            rec = {
                "m": m, "j": j, "criterion": crit, "method": method,
                "status": "CAP", "seconds": CAP_SECONDS, "iterations": None,
                "value": None, "efficiency_bound": None, "certified": False, "support_size": None,
            }
        if method == "pairwise" and rec["status"] == "OK":
            pw_vals[(m, crit, j)] = rec["value"]
        pw_val = pw_vals.get((m, crit, j))
        if rec["status"] == "OK" and pw_val is not None and pw_val != 0.0:
            rec["rel_value_diff"] = abs(rec["value"] - pw_val) / abs(pw_val)
        else:
            rec["rel_value_diff"] = None
        rows.append(rec)
        print(
            f"m={m} {crit} j={j:2d} {method:14s} -> {rec['status']} "
            f"s={rec['seconds']} it={rec['iterations']} cert={rec['certified']}",
            flush=True,
        )

    wall_s = time.perf_counter() - t_start
    payload = {"header": header, "wall_seconds": wall_s, "rows": rows}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(_format_summary(header, rows, wall_s), encoding="utf-8")
    print(f"Done in {wall_s:.1f}s")


if __name__ == "__main__":
    main()
