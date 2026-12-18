"""Run the #2104 GPU verification protocol (re-scoped 2026-12-17) and emit results.json."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

MAIN_HEAD = "691617a7b1451eadf8880793f92e12c145c93609"  # includes merged #2114 (PR #2119)
PR2116_HEAD = "1df53c4c0ff318273c535e610435d0ef93582227"  # feat/2116-maximin-screen-a
REPO_URL = "https://github.com/JohnnyZPiggy/TorchOED.git"


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return {
        "cmd": " ".join(cmd),
        "returncode": p.returncode,
        "wall_s": round(time.perf_counter() - t0, 3),
        "stdout": p.stdout,
        "stderr": p.stderr,
    }


def _env_with_pythonpath(repo: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "src")
    return env


def _host_info() -> dict:
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    driver = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        driver = out.splitlines()[0] if out else None
    except Exception:
        pass
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {
        "gpu": gpu,
        "driver": driver,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "cpu": cpu,
        "platform": platform.platform(),
    }


def _measure_cuda_subsolve_delta(repo: Path) -> dict:
    code = (
        "import json, torch; from torchoed import maximin_design; "
        "x = torch.linspace(0.0, 1.0, 5_001, dtype=torch.float64); "
        "b = torch.linspace(1.0, 5.0, 8, dtype=torch.float64)[:, None]; "
        "e = torch.exp(-b * x[None, :]); "
        "F_cpu = torch.stack((e, -x[None, :] * e), dim=-1); "
        "rc = maximin_design(F_cpu, 'D', method='interior'); "
        "rg = maximin_design(F_cpu.cuda(), 'D', method='interior'); "
        "d = abs(float(rg['ratio_bound']) - float(rc['ratio_bound'])); "
        "print(json.dumps({'cpu_ratio_bound': float(rc['ratio_bound']), "
        "'cuda_ratio_bound': float(rg['ratio_bound']), 'abs_delta_ratio_bound': d, "
        "'cpu_reason': rc['reason'], 'cuda_reason': rg['reason']}))"
    )
    res = _run([sys.executable, "-c", code], cwd=repo, env=_env_with_pythonpath(repo))
    if res["returncode"] != 0:
        raise RuntimeError(f"Delta measurement failed: {res['stderr']}")
    return json.loads(res["stdout"].strip().splitlines()[-1])


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results.json")
    work_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/content/torchoed_2104")
    if not work_dir.exists():
        subprocess.run(["git", "clone", REPO_URL, str(work_dir)], check=True)
    subprocess.run(["git", "fetch", "origin", MAIN_HEAD, PR2116_HEAD], cwd=work_dir, check=True)

    # Step 1a: #2114 head (merged into main)
    subprocess.run(["git", "checkout", "--force", MAIN_HEAD], cwd=work_dir, check=True)
    test_2114 = _run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_maximin_cpu_subsolve.py"],
        cwd=work_dir,
        env=_env_with_pythonpath(work_dir),
    )
    delta_2114 = _measure_cuda_subsolve_delta(work_dir)

    # Step 1b: #2116 head
    subprocess.run(["git", "checkout", "--force", PR2116_HEAD], cwd=work_dir, check=True)
    test_2116 = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_maximin_screen_299.py",
            "tests/test_maximin_screen_a_302.py",
            "tests/test_maximin_float32_scan.py",
        ],
        cwd=work_dir,
        env=_env_with_pythonpath(work_dir),
    )

    payload = {
        "issue": 2104,
        "host": _host_info(),
        "step1_2114": {
            "head_sha": MAIN_HEAD,
            "pytest": test_2114,
            "cuda_subsolve_delta": delta_2114,
        },
        "step1_2116": {
            "head_sha": PR2116_HEAD,
            "pytest": test_2116,
        },
        "step2": {
            "skipped": True,
            "reason": "#2116 handoff reported screened=0 on S1-M2 for A (vanishing multipliers, §302 (e)).",
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
