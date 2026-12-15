"""P9 continuum certificates for §231 and §235 using box_maximin_design(master="interior"), #1889."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
from torchoed import box_hessian_bounds
from torchoed.robust import box_maximin_design

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DT = torch.float64


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_row(kind: str, idx: int) -> None:
    torch.set_num_threads(1)
    if kind == "mm":
        mod = _load("reports/p9-mm-maximin-exit/bench.py", "mm_bench")
        lo_v, hi_v, pts, _, atoms, _, ref = mod.CASES[idx]
        x = torch.cat((torch.arange(1, 201, dtype=DT) / 200, torch.tensor(pts, dtype=DT))).unique()
        kw = dict(whiten=True, metric_hessian_bounds=lambda l, h, c: box_hessian_bounds("michaelis_menten", x, l, h, metric=c))
        model_name = "michaelis_menten"
    else:
        mod = _load("reports/p9-expdecay-maximin-exit/bench.py", "exp_bench")
        lo_v, hi_v, pts, _, atoms, _, ref = mod.CASES[idx][:7]
        x = torch.cat((torch.arange(1001, dtype=DT) / 1000, torch.tensor(pts, dtype=DT))).unique()
        kw = {}
        model_name = "exp_decay"
    lo_t, hi_t = torch.tensor([1.0, lo_v], dtype=DT), torch.tensor([1.0, hi_v], dtype=DT)
    t0 = time.perf_counter()
    r = box_maximin_design(
        lambda th: mod.features(x, th[1]),
        lambda l, h: box_hessian_bounds(model_name, x, l, h),
        lo_t, hi_t, eps=0.005, tol=1e-6, max_boxes=2048, master="interior", **kw,
    )
    sec = time.perf_counter() - t0
    val, where = mod.rescore(x, r["weights"], mod.grid(lo_v, hi_v, atoms, 100_000))
    verdict = "MATCH" if val >= ref - 1e-3 else "NO MATCH"
    if val > ref + 1e-9:
        verdict = "FAIL (bug)"
        if kind == "exp":
            fine, _ = mod.rescore(x, r["weights"], mod.grid(lo_v, hi_v, atoms, 200_000))
            verdict = "FAIL (bug)" if fine > ref + 1e-9 else "GRID RESOLUTION"
    lo_log, hi_log = float(r["lower"]), float(r["upper"])
    lo_exp = math.exp(lo_log) if math.isfinite(lo_log) else 0.0
    hi_exp = math.exp(hi_log) if math.isfinite(hi_log) else float("inf")
    print(json.dumps({
        "model": f"{model_name} ({'§231' if kind == 'mm' else '§235'})",
        "interval": [lo_v, hi_v], "seconds": sec,
        "rounds": int(r["rounds"]), "boxes": int(r["boxes"]), "reason": str(r["reason"]),
        "lower_log": lo_log if math.isfinite(lo_log) else str(lo_log),
        "upper_log": hi_log if math.isfinite(hi_log) else str(hi_log),
        "lower_exp": lo_exp, "upper_exp": hi_exp if math.isfinite(hi_exp) else str(hi_exp),
        "rescore": val, "minimizing_param": where, "published": ref, "verdict": verdict,
        "contains_published": bool(lo_exp <= ref <= hi_exp),
    }, allow_nan=False))


def main() -> None:
    rows = []
    for kind in ("mm", "exp"):
        for idx in range(3):
            t0 = time.monotonic()
            try:
                p = subprocess.run([sys.executable, str(Path(__file__).resolve()), kind, str(idx)],
                                   capture_output=True, text=True, timeout=240)
                if p.returncode:
                    rows.append({"model": kind, "index": idx, "seconds": time.monotonic() - t0,
                                 "reason": "error", "verdict": "FAIL", "error": p.stderr.strip().splitlines()[-1]})
                else:
                    rows.append(json.loads(p.stdout))
            except subprocess.TimeoutExpired:
                rows.append({"model": kind, "index": idx, "seconds": time.monotonic() - t0,
                             "reason": "timeout_240s", "verdict": "TIMEOUT"})
            print(json.dumps(rows[-1]), flush=True)
    env = {"cpu": platform.processor(), "python": platform.python_version(),
           "torch": torch.__version__, "threads": 1}
    (ROOT / "results.json").write_text(json.dumps({"environment": env, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P9 box continuum certificates with `master=\"interior\"` (§231, §235, #1889)", "",
        f"Environment: `{env}`",
        "Command: `.venv\\Scripts\\python.exe reports/p9-box-interior/run.py` (`eps=0.005`, `tol=1e-6`, `max_boxes=2048`, 240 s/row)", "",
        "| Model | Interval | Seconds | Rounds | Boxes | Reason | [exp(L), exp(U)] | Rescore (100k) | Published | Contains pub? | Verdict |",
        "|---|---|---:|---:|---:|---|---|---:|---:|---|---|",
    ]
    for r in rows:
        if "lower_exp" in r:
            lines.append(
                f"| {r['model']} | {r['interval']} | {r['seconds']:.2f} | {r['rounds']} | {r['boxes']} | {r['reason']} | "
                f"[{r['lower_exp']:.6f}, {r['upper_exp']:.6f}] | {r['rescore']:.9f} | {r['published']:.9f} | "
                f"{r['contains_published']} | {r['verdict']} |"
            )
        else:
            lines.append(f"| {r['model']} | idx={r['index']} | {r['seconds']:.2f} | — | — | {r['reason']} | — | — | — | — | {r['verdict']} |")
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        _run_row(sys.argv[1], int(sys.argv[2]))
    else:
        main()
