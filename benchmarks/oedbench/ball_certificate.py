"""Grid-free ball_certificate evaluation of the 15 quadratic ball catalogue designs."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
from torchoed import ball_certificate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.oedbench.catalogue_grid import features

CAT_PATH = ROOT / "reports/i1-catalogue-ball/catalogue.json"
OUT_DIR = ROOT / "reports/i1-catalogue-ball-cert"


def eval_entry(entry: dict) -> dict:
    X = torch.tensor([s["point"] for s in entry["support"]], dtype=torch.float64)
    w = torch.tensor([s["weight"] for s in entry["support"]], dtype=torch.float64)
    k, crit = entry["k"], entry["criterion"]
    depth = 3 if k <= 5 else 2
    B = None
    if crit == "I":
        _, F = features("ball-grid5", k, "quadratic")
        B = F.mT @ F / len(F)
        B = 0.5 * (B + B.mT)
    t0 = time.perf_counter()
    res = ball_certificate(X, w, crit, B=B, depth=depth)
    sec = time.perf_counter() - t0
    return dict(id=entry["id"], k=k, criterion=crit, depth=depth, status="PASS",
                catalogue_value=float(entry["value"]), value=float(res["value"]),
                upper=float(res["upper"]), efficiency_bound=float(res["efficiency_bound"]),
                catalogue_efficiency_bound=float(entry["efficiency_bound"]), seconds=sec)


def write_summary(data: dict) -> None:
    lines = [
        "# I1 Ball Catalogue — Grid-Free `ball_certificate` Results",
        "",
        f"Commit `{data['git_sha'][:8]}` · CPU: {data['cpu']} · Python {data['python']} · PyTorch {data['torch']} · threads: {data['threads']} · total: {data['total_seconds']:.2f} s.",
        "",
        "| ID | k | Crit | Depth | Status | Cat. Value | Cert. Value | Upper | Ball Eff. Bound | Grid Eff. Bound | Seconds |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["entries"]:
        if r["status"] == "PASS":
            lines.append(
                f"| {r['id']} | {r['k']} | {r['criterion']} | {r['depth']} | PASS | "
                f"{r['catalogue_value']:.8f} | {r['value']:.8f} | {r['upper']:.8f} | "
                f"{r['efficiency_bound']:.6f} | {r['catalogue_efficiency_bound']:.6f} | {r['seconds']:.2f} |"
            )
        else:
            lines.append(
                f"| {r['id']} | {r['k']} | {r['criterion']} | {r['depth']} | NOT_RUN | "
                f"{r['catalogue_value']:.8f} | — | — | — | {r['catalogue_efficiency_bound']:.6f} | {r['seconds']:.2f} |"
            )
    lines += [
        "",
        "These are float64 bounds (`docs/P4_GATE.md` §173), not interval certificates; `depth` controls the overestimation gap at rate O(2^-depth).",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> dict:
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    quads = [e for e in cat["entries"] if e["model"] == "quadratic"]
    if len(sys.argv) == 3 and sys.argv[1] == "--row":
        entry = next(e for e in quads if e["id"] == sys.argv[2])
        print(json.dumps(eval_entry(entry)))
        return {}
    cpu = (subprocess.check_output(["powershell", "-NoProfile", "-Command",
           "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
           if sys.platform == "win32" else platform.processor())
    t_all = time.perf_counter()
    rows = []
    for e in quads:
        t0 = time.perf_counter()
        try:
            out = subprocess.check_output(
                [sys.executable, __file__, "--row", e["id"]], timeout=600, text=True
            )
            row = json.loads(out.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            row = dict(id=e["id"], k=e["k"], criterion=e["criterion"],
                       depth=3 if e["k"] <= 5 else 2, status="NOT_RUN",
                       reason="exceeded 600s CPU row limit",
                       catalogue_value=float(e["value"]),
                       catalogue_efficiency_bound=float(e["efficiency_bound"]),
                       seconds=time.perf_counter() - t0)
        rows.append(row)
        print(row["id"], row["status"], f"{row['seconds']:.2f}s", row.get("efficiency_bound"), flush=True)
    data = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                cpu=cpu, python=platform.python_version(), torch=torch.__version__,
                threads=torch.get_num_threads(), total_seconds=time.perf_counter() - t_all,
                entries=rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    write_summary(data)
    return data


if __name__ == "__main__":
    main()
