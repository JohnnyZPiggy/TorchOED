"""I1 ball catalogue: §182 Taylor bounds (L = 3..6) vs §173 Bernstein bounds (#1392)."""
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import torch
from torchoed import ball_certificate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.oedbench.catalogue_grid import features

CAT_PATH = ROOT / "reports/i1-catalogue-ball/catalogue.json"
OLD_RES_PATH = ROOT / "reports/i1-catalogue-ball-cert/results.json"
OUT_DIR = Path(__file__).resolve().parent
DEPTHS = (3, 4, 5, 6)
PER_DEPTH_TIMEOUT = 300.0


def _eval_one(entry: dict, method: str, depth: int) -> dict:
    X = torch.tensor([s["point"] for s in entry["support"]], dtype=torch.float64)
    w = torch.tensor([s["weight"] for s in entry["support"]], dtype=torch.float64)
    k, crit = entry["k"], entry["criterion"]
    B = None
    if crit == "I":
        _, F = features("ball-grid5", k, "quadratic")
        B = F.mT @ F / len(F)
        B = 0.5 * (B + B.mT)
    t0 = time.perf_counter()
    res = ball_certificate(X, w, crit, B=B, depth=depth, method=method)
    sec = time.perf_counter() - t0
    return dict(
        status="PASS",
        depth=depth,
        value=float(res["value"]),
        upper=float(res["upper"]),
        efficiency_bound=float(res["efficiency_bound"]),
        seconds=sec,
    )


def _median_or_none(vals: list[float]) -> float | None:
    return float(statistics.median(vals)) if vals else None


def _build_summary(data: dict) -> str:
    lines = [
        "# I1 Ball Catalogue — §182 Taylor vs §173 Bernstein `ball_certificate`",
        "",
        f"- Main SHA: `{data['git_sha']}`",
        f"- CPU: {data['cpu']}",
        f"- Python: {data['python']} · PyTorch: {data['torch']} · threads: {data['threads']}",
        f"- Command: `{data['command']}`",
        f"- Total wall time: {data['total_seconds']:.2f} s",
        "",
        "## Per-criterion medians and ≥ 0.99 counts",
        "",
        "| Crit | Bernstein (old depth) | Taylor L=3 | Taylor L=4 | Taylor L=5 | Taylor L=6 | ≥ 0.99 at L=6 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for crit in ("D", "A", "I"):
        m = data["medians"][crit]
        def _fmt(dkey: str) -> str:
            info = m[dkey]
            if info["median"] is None:
                return f"— ({info['n_pass']}/{info['n_total']})"
            suffix = "" if info["n_pass"] == info["n_total"] else f" ({info['n_pass']}/{info['n_total']})"
            return f"{info['median']:.6f}{suffix}"
        lines.append(
            f"| {crit} | {m['bernstein']['median']:.6f} | {_fmt('3')} | {_fmt('4')} | {_fmt('5')} | {_fmt('6')} | "
            f"{m['6']['n_ge_099']}/{m['6']['n_total']} |"
        )
    lines += [
        "",
        "## Per-design results",
        "",
        "| ID | k | Crit | Bern. (old/rescore) | Taylor L=3 (eff / s) | Taylor L=4 (eff / s) | Taylor L=5 (eff / s) | Taylor L=6 (eff / s) |",
        "|---|---:|---|---:|---|---|---|---|",
    ]
    for e in data["entries"]:
        b_old = e["bernstein_old"]
        b_re = e["bernstein_rescored"]
        b_str = f"{b_re['efficiency_bound']:.6f} (L={b_re['depth']}, {'match' if b_re['matches_old'] else 'DIFF'})"
        cols = []
        for d in DEPTHS:
            td = e["taylor"][str(d)]
            if td["status"] == "PASS":
                cols.append(f"{td['efficiency_bound']:.6f} ({td['seconds']:.2f}s)")
            else:
                cols.append(f"SKIPPED_TIME ({td['seconds']:.0f}s)")
        lines.append(f"| {e['id']} | {e['k']} | {e['criterion']} | {b_str} | " + " | ".join(cols) + " |")
    lines += [
        "",
        "Float64 bounds (`docs/P4_GATE.md` §173, §182), not interval certificates. "
        "Each `(design, depth)` call has a 300 s (5 min) timeout; if depth `L` hits `SKIPPED_TIME`, deeper levels `> L` are also marked `SKIPPED_TIME` because `_ball_taylor_max` evaluates levels `0..depth` sequentially.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    quads = [e for e in cat["entries"] if e["model"] == "quadratic"]
    if len(sys.argv) == 5 and sys.argv[1] == "--eval":
        rid, method, depth = sys.argv[2], sys.argv[3], int(sys.argv[4])
        entry = next(e for e in quads if e["id"] == rid)
        print(json.dumps(_eval_one(entry, method, depth)))
        return

    old_res = {r["id"]: r for r in json.loads(OLD_RES_PATH.read_text(encoding="utf-8"))["entries"]}
    cpu = (
        subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
        ).strip()
        if sys.platform == "win32"
        else platform.processor()
    )
    t_all = time.perf_counter()
    entries = []
    for e in quads:
        rid = e["id"]
        old = old_res[rid]
        b_depth = int(old["depth"])
        b_re = _eval_one(e, "bernstein", b_depth)
        b_re["matches_old"] = abs(b_re["efficiency_bound"] - float(old["efficiency_bound"])) <= 1e-12
        taylor_res: dict[str, dict] = {}
        timed_out = False
        for depth in DEPTHS:
            if timed_out:
                taylor_res[str(depth)] = dict(
                    status="SKIPPED_TIME",
                    depth=depth,
                    reason="prior depth exceeded 300s timeout",
                    seconds=0.0,
                )
                continue
            t0 = time.perf_counter()
            try:
                out = subprocess.check_output(
                    [sys.executable, __file__, "--eval", rid, "taylor", str(depth)],
                    timeout=PER_DEPTH_TIMEOUT,
                    text=True,
                )
                td = json.loads(out.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                td = dict(
                    status="SKIPPED_TIME",
                    depth=depth,
                    reason="exceeded 300s per-depth timeout",
                    seconds=time.perf_counter() - t0,
                )
                timed_out = True
            taylor_res[str(depth)] = td
            print(f"{rid} L={depth}: {td['status']} eff={td.get('efficiency_bound')} ({td['seconds']:.2f}s)", flush=True)
        entries.append(
            dict(
                id=rid,
                k=int(e["k"]),
                criterion=e["criterion"],
                catalogue_value=float(e["value"]),
                catalogue_efficiency_bound=float(e["efficiency_bound"]),
                bernstein_old=dict(
                    depth=b_depth,
                    value=float(old["value"]),
                    upper=float(old["upper"]),
                    efficiency_bound=float(old["efficiency_bound"]),
                ),
                bernstein_rescored=b_re,
                taylor=taylor_res,
            )
        )

    medians: dict[str, dict] = {}
    for crit in ("D", "A", "I"):
        sub = [e for e in entries if e["criterion"] == crit]
        crit_m: dict[str, dict] = {
            "bernstein": dict(
                median=_median_or_none([e["bernstein_rescored"]["efficiency_bound"] for e in sub]),
                n_pass=len(sub),
                n_total=len(sub),
                n_ge_099=sum(1 for e in sub if e["bernstein_rescored"]["efficiency_bound"] >= 0.99),
            )
        }
        for d in DEPTHS:
            vals = [e["taylor"][str(d)]["efficiency_bound"] for e in sub if e["taylor"][str(d)]["status"] == "PASS"]
            crit_m[str(d)] = dict(
                median=_median_or_none(vals),
                n_pass=len(vals),
                n_total=len(sub),
                n_ge_099=sum(1 for v in vals if v >= 0.99),
            )
        medians[crit] = crit_m

    data = dict(
        git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        cpu=cpu,
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        command=".venv\\Scripts\\python.exe reports/i1-catalogue-ball-cert-taylor/run.py",
        total_seconds=time.perf_counter() - t_all,
        medians=medians,
        entries=entries,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    (OUT_DIR / "summary.md").write_text(_build_summary(data), encoding="utf-8", newline="\n")
    print(f"DONE total={data['total_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
