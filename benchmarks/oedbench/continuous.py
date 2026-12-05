"""OEDBench grid-free column: continuous_design on the k <= 4 quadratic cube problems."""
import json
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import time

import torch
from torchoed import continuous_design

moments = runpy.run_path(str(Path(__file__).with_name("run.py")))["moments"]


def solve(problem: dict) -> dict:
    k, criterion = problem["k"], problem["criterion"]
    if k == 5:
        return dict(id=problem["id"], status="NOT_RUN",
                    reason="k=5 not run: 40**5 Bernstein entries exceed the 10**7 default memory budget")
    tick = time.perf_counter()
    r = continuous_design(k, criterion, B=moments(k) if criterion == "I" else None,
                          depth=3, max_depth=3, max_elements=40**k)
    value = float(r["value"]) if criterion == "D" else -float(r["value"])
    return dict(
        id=problem["id"], status="PASS", value=value, reason=r["reason"],
        efficiency_bound=float(r["efficiency_bound"]), upper=float(r["upper"]),
        depth=int(r["depth"]), iterations=int(r["iterations"]),
        support=[dict(point=[round(v, 6) for v in pt], weight=float(w))
                 for pt, w in zip(r["X"].tolist(), r["weights"].tolist())],
        seconds=time.perf_counter() - tick,
    )


def _summary(data: dict) -> str:
    lines = [
        "# OEDBench grid-free column (continuous_design, k <= 4)",
        f"CPU: {data['cpu']}; Python: {data['python']}; torch: {data['torch']}; "
        f"threads: {data['threads']}; source: {data['git_sha']}; total: {data['total_seconds']:.6f}s.",
        "| problem | grid value | grid-free value | gain | efficiency bound | reason | iterations | support size | seconds |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    pos = zero = neg = 0
    for row in data["results"]:
        gv = f"{row['grid_value']:.12g}"
        if row["status"] == "PASS":
            g = row["gain"]
            pos += g > 1e-9; zero += abs(g) <= 1e-9; neg += g < -1e-9
            lines.append(f"| {row['id']} | {gv} | {row['value']:.12g} | {g:.6e} | "
                         f"{row['efficiency_bound']:.12g} | {row['reason']} | "
                         f"{row['iterations']} | {len(row['support'])} | {row['seconds']:.6f} |")
        else:
            lines.append(f"| {row['id']} | {gv} | - | - | - | NOT_RUN | - | - | - |")
    lines.append(f"Gains (PASS): >1e-9: {pos}; |gain| <= 1e-9: {zero}; <-1e-9: {neg}.")
    return "\n".join(lines) + "\n"


def main(out: str = "reports/i1-oedbench-continuous/results.json") -> dict:
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    problems = json.loads(Path(__file__).with_name("problems.json").read_text(encoding="utf-8"))["problems"]
    seed = json.loads((root / "reports/i1-oedbench-seed/results.json").read_text(encoding="utf-8"))["results"]
    grid_values = {row["id"]: row["value"] for row in seed}
    cpu = (subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                          capture_output=True, text=True, check=True).stdout.strip()
           if sys.platform == "win32" else platform.processor())
    data = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                python=platform.python_version(), torch=torch.__version__, cpu=cpu,
                threads=torch.get_num_threads(), total_seconds=0.0, results=[])
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    for problem in problems:
        row = (dict(id=problem["id"], status="NOT_RUN", reason="1800s wall budget exhausted")
               if time.perf_counter() - started >= 1800 else solve(problem))
        row["grid_value"] = grid_values[problem["id"]]
        if row["status"] == "PASS":
            row["gain"] = row["value"] - row["grid_value"]
        data["results"].append(row)
        data["total_seconds"] = time.perf_counter() - started
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(row["id"], row["status"], flush=True)
    path.with_name("summary.md").write_text(_summary(data), encoding="utf-8")
    return data


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/i1-oedbench-continuous/results.json")
