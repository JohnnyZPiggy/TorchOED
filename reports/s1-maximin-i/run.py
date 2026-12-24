"""S1-M1/S1-M2 certified maximin I benchmark: screen=False vs True (#2268)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parent.name == "s1-maximin-i") else Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.s1.cases import load_case
from torchoed import maximin_design

CAP_S = 1800.0


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _gpu_model() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return "none"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return os.environ.get("RUN_GIT_SHA", "unknown")


def _check_frozen() -> str:
    return subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "s1" / "cases.py"), "--check"],
        cwd=REPO_ROOT, text=True,
    ).strip()


def _make_B(K: int) -> torch.Tensor:
    b0 = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64)
    return b0.unsqueeze(0).expand(K, 2, 2).contiguous().clone()


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json")
    torch.set_num_threads(1)

    t_start_wall = time.perf_counter()
    t_start_cpu = time.process_time()

    check_out = _check_frozen()
    print(f"[check]\n{check_out}", flush=True)

    runs: list[dict] = []
    ratios: dict[str, float | None] = {}

    for case in ("S1-M1", "S1-M2"):
        F = load_case(case)
        K, m, p = int(F.shape[0]), int(F.shape[1]), int(F.shape[2])
        B = _make_B(K)
        case_rows: dict[bool, dict] = {}
        for screen in (False, True):
            elapsed_wall = time.perf_counter() - t_start_wall
            if elapsed_wall >= CAP_S:
                row = {
                    "case": case, "m": m, "K": K, "p": p, "screen": screen,
                    "status": "NOT_RUN", "elapsed_wall_before_s": elapsed_wall,
                }
                runs.append(row)
                case_rows[screen] = row
                print(json.dumps(row), flush=True)
                continue
            print(f"[run] {case} (m={m}, K={K}, p={p}) screen={screen} ...", flush=True)
            t0_w = time.perf_counter()
            t0_c = time.process_time()
            sol = maximin_design(F, "I", B=B, method="interior", screen=screen)
            w_s = time.perf_counter() - t0_w
            c_s = time.process_time() - t0_c
            row = {
                "case": case,
                "m": m,
                "K": K,
                "p": p,
                "screen": screen,
                "status": "OK",
                "wall_s": w_s,
                "cpu_s": c_s,
                "reason": sol["reason"],
                "ratio_bound": float(sol["ratio_bound"]),
                "ratio_bound_certified": float(sol["ratio_bound_certified"]),
                "worst_efficiency_lower": float(sol["worst_efficiency_lower"]),
                "iterations": int(sol["iterations"]),
            }
            if screen:
                row["screened"] = int(sol.get("screened", 0))
            runs.append(row)
            case_rows[screen] = row
            print(json.dumps(row), flush=True)
        if case_rows[False]["status"] == "OK" and case_rows[True]["status"] == "OK":
            ratios[case] = case_rows[True]["wall_s"] / case_rows[False]["wall_s"]
        else:
            ratios[case] = None

    total_wall = time.perf_counter() - t_start_wall
    total_cpu = time.process_time() - t_start_cpu

    by_key = {(r["case"], r["screen"]): r for r in runs}
    m2_f = by_key[("S1-M2", False)]
    m2_t = by_key[("S1-M2", True)]
    m1_f = by_key[("S1-M1", False)]
    m1_t = by_key[("S1-M1", True)]

    p1 = "HIT" if (m2_t["status"] == "OK" and m2_t["reason"] == "certified") else "MISS"
    p2 = (
        "HIT"
        if (
            m2_f["status"] == "OK"
            and m2_t["status"] == "OK"
            and m2_f["ratio_bound_certified"] >= 1.0 - 1e-6
            and m2_t["ratio_bound_certified"] >= 1.0 - 1e-6
        )
        else "MISS"
    )
    p3 = (
        "HIT"
        if (ratios["S1-M2"] is not None and ratios["S1-M2"] <= 1.0)
        else "MISS"
    )
    p4_checks = []
    for f_row, t_row in ((m1_f, m1_t), (m2_f, m2_t)):
        if f_row["status"] == "OK" and t_row["status"] == "OK":
            p4_checks.append(abs(f_row["worst_efficiency_lower"] - t_row["worst_efficiency_lower"]) <= 1e-6)
        else:
            p4_checks.append(False)
    p4 = "HIT" if all(p4_checks) else "MISS"

    payload = {
        "issue": 2268,
        "git_sha": _git_sha(),
        "env": {
            "cpu_model": _cpu_model(),
            "gpu_model": _gpu_model(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "num_threads": torch.get_num_threads(),
        },
        "frozen_check": check_out,
        "total_wall_s": total_wall,
        "total_cpu_s": total_cpu,
        "runs": runs,
        "screen_true_over_false_wall_ratio": ratios,
        "predictions": {"P1": p1, "P2": p2, "P3": p3, "P4": p4},
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {out_path} wall={total_wall:.3f}s cpu={total_cpu:.3f}s", flush=True)


if __name__ == "__main__":
    main()
