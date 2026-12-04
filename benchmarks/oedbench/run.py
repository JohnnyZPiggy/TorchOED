"""Seed OEDBench catalogue: finite-grid and whole-cube float64 certificates."""
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

import torch
from torchoed import approximate_design, box_certificate, polynomial_features


def moments(k):
    unit = torch.eye(k, dtype=torch.int64)
    i, j = torch.triu_indices(k, k, offset=1)
    alpha = torch.cat((unit.new_zeros((1, k)), unit, 2*unit, unit[i]+unit[j]))
    powers = alpha[:, None, :] + alpha[None, :, :]
    return torch.where(powers % 2 == 0, 1/(powers.double()+1), 0).prod(-1)


def solve(problem):
    k, degree, criterion, levels = (problem[n] for n in ("k", "degree", "criterion", "levels"))
    if (type(k) is not int or not 1 <= k <= 6 or type(degree) is not int or degree != 2
            or criterion not in ("D", "A", "I") or type(levels) is not int or levels < 3):
        raise ValueError("require k=1..6, degree=2, criterion D/A/I, integer levels>=3")
    tick = time.perf_counter()
    axis = torch.linspace(-1, 1, levels, dtype=torch.float64)
    grid = axis[:, None] if k == 1 else torch.cartesian_prod(*[axis]*k)
    F = polynomial_features(grid, degree)
    B = moments(k) if criterion == "I" else None
    r = approximate_design(F, criterion, B=B)
    keep = r["weights"] > 1e-6
    row = dict(id=problem["id"], status="PASS", value=float(r["value"]),
                grid_efficiency_bound=r["efficiency_bound"], box_upper=None,
                box_efficiency_bound=None, iterations=r["iterations"],
                support=[dict(point=[round(v, 6) for v in point], weight=float(weight))
                         for point, weight in zip(grid[keep].tolist(), r["weights"][keep])],
                seconds=0.)
    try:
        c = box_certificate(grid, r["weights"], criterion, B=B, depth=3,
                            max_elements=(5 * 2**3)**k)
        row.update(box_upper=c["upper"], box_efficiency_bound=c["efficiency_bound"])
    except (MemoryError, ValueError) as error:
        if k != 5:
            raise
        row.update(status="BLOCKED", error=type(error).__name__)
    row["seconds"] = time.perf_counter()-tick
    return row


def main(out="reports/i1-oedbench-seed/results.json"):
    started = time.perf_counter()
    problems = json.loads(Path(__file__).with_name("problems.json").read_text(encoding="utf-8"))["problems"]
    root = Path(__file__).resolve().parents[2]
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command",
        "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, check=True).stdout.strip() if sys.platform == "win32" else platform.processor()
    data = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                python=platform.python_version(), torch=torch.__version__, cpu=cpu,
                threads=torch.get_num_threads(), total_seconds=0., results=[])
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    for problem in problems:
        if time.perf_counter()-started >= 1800:
            row = dict(id=problem["id"], status="NOT_RUN", reason="1800s wall budget exhausted")
        else:
            if problem["k"] == 5:
                tick = time.perf_counter()
                try:
                    child = subprocess.run([sys.executable, __file__, "--problem", json.dumps(problem)],
                        capture_output=True, text=True, check=True,
                        timeout=min(600, 1800-(time.perf_counter()-started)))
                    row = json.loads(child.stdout)
                except subprocess.TimeoutExpired:
                    row = dict(id=problem["id"], status="BLOCKED", box_upper=None,
                               box_efficiency_bound=None, error="time",
                               seconds=time.perf_counter()-tick)
            else:
                row = solve(problem)
        data["results"].append(row)
        data["total_seconds"] = time.perf_counter()-started
        path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(row["id"], row["status"], flush=True)
    return data


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--problem":
        print(json.dumps(solve(json.loads(sys.argv[2])), allow_nan=False))
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "reports/i1-oedbench-seed/results.json")
