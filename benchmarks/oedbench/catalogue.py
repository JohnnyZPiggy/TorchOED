"""Certified cube quadratic catalogue; reuse k<=5 and compute only k=6."""
import json
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
helpers = runpy.run_path(str(Path(__file__).with_name("continuous.py")))
moments = helpers["moments"]
SOURCE = "reports/i1-oedbench-continuous/results.json"
OUT = "reports/i1-catalogue/catalogue.json"


def main() -> dict:
    started = time.monotonic()
    previous = json.loads((ROOT/SOURCE).read_text(encoding="utf-8"))
    reused = {r["id"]: r for r in previous["results"] if r["status"] == "PASS"}
    problems = json.loads(Path(__file__).with_name("problems.json").read_text(encoding="utf-8"))["problems"]
    problems += [dict(id=f"cube-k6-quad-{c}", k=6, degree=2, criterion=c) for c in ("D", "A", "I")]
    cpu = (subprocess.check_output(["powershell", "-NoProfile", "-Command",
           "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
           if sys.platform == "win32" else platform.processor())
    data = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                cpu=cpu, python=platform.python_version(), torch=torch.__version__,
                threads=torch.get_num_threads(), total_seconds=0., entries=[])
    path = ROOT/OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    for problem in problems:
        old = problem["k"] <= 5
        row = (reused[problem["id"]] if old else
               dict(id=problem["id"], status="NOT_RUN", reason="1800s wall budget exhausted")
               if time.monotonic()-started >= 1800 else helpers["solve"](problem))
        entry = dict(problem, **row, model="full quadratic, polynomial_features(X, 2)",
                     region="cube [-1, 1]^k", value_sign="log det M for D; −tr(B M⁻¹) for A/I",
                     certificate="§166 Bernstein box bound, float64, not an interval certificate",
                     source_mode="reused" if old else "computed", source_report=SOURCE if old else OUT,
                     source_git_sha=previous["git_sha"] if old else data["git_sha"])
        data["entries"].append(entry)
        data["total_seconds"] = time.monotonic()-started
        path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(entry["id"], entry["status"], entry["source_mode"], flush=True)
    lines = ["| id | k | criterion | value | efficiency lower bound | support size | source |",
             "|---|---:|---|---:|---:|---:|---|"]
    for r in data["entries"]:
        value = f"{r['value']:.12g}" if r["status"] == "PASS" else "NOT_RUN"
        bound = f"{r['efficiency_bound']:.12f}" if r["status"] == "PASS" else "-"
        lines.append(f"| {r['id']} | {r['k']} | {r['criterion']} | {value} | {bound} | "
                     f"{len(r.get('support', []))} | {r['source_mode']}: {r['source_report']} @ {r['source_git_sha']} |")
    lines += ["", f"Catalogue source {data['git_sha']}; CPU {cpu}; Python {data['python']}; "
              f"torch {data['torch']}; threads {data['threads']}; total {data['total_seconds']:.6f}s.",
              "k<=5 rows are reused with their source report git_sha; only k=6 is newly computed. "
              "Certificates are float64 Bernstein bounds, not interval certificates."]
    path.with_name("README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    main()
