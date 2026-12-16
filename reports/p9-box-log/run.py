"""P9 continuum certificates in log-parameters (§281) vs original parameters (§206) for §231 and §235 (#1960)."""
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


def _norm_features(kind: str, x: torch.Tensor, p_val: torch.Tensor) -> torch.Tensor:
    if kind == "mm":
        s = x / (x + torch.exp(p_val))
        return torch.stack((s, -s * (1.0 - s)), dim=1)
    z = x * torch.exp(p_val)
    ez = torch.exp(-z)
    return torch.stack((ez, -z * ez), dim=1)


def _run_row(mode: str, kind: str, idx: int, eps: float = 0.005) -> None:
    torch.set_num_threads(1)
    interior = _load("reports/p9-box-interior/run.py", "p9_interior")
    if kind == "mm":
        mod = _load("reports/p9-mm-maximin-exit/bench.py", "mm_bench")
        lo_v, hi_v, pts, _, atoms, _, ref = mod.CASES[idx]
        n = 200 if mode == "log" else (100 if idx == 2 else 200)
        x = torch.cat((torch.arange(1, n + 1, dtype=DT) / n, torch.tensor(pts, dtype=DT))).unique()
        model_name, local_det = ("michaelis_menten_log" if mode == "log" else "michaelis_menten"), interior._mm_local
    else:
        mod = _load("reports/p9-expdecay-maximin-exit/bench.py", "exp_bench")
        lo_v, hi_v, pts, _, atoms, _, ref = mod.CASES[idx][:7]
        x = torch.cat((torch.arange(1001, dtype=DT) / 1000, torch.tensor(pts, dtype=DT))).unique()
        model_name, local_det = ("exp_decay_log" if mode == "log" else "exp_decay"), interior._exp_local
    lo_t = torch.tensor([1.0, math.log(lo_v) if mode == "log" else lo_v], dtype=DT)
    hi_t = torch.tensor([1.0, math.log(hi_v) if mode == "log" else hi_v], dtype=DT)
    feat_fn = (lambda th: _norm_features(kind, x, th[1])) if mode == "log" else (lambda th: mod.features(x, th[1]))
    t0 = time.perf_counter()
    r = box_maximin_design(
        feat_fn, lambda l, h: box_hessian_bounds(model_name, x, l, h),
        lo_t, hi_t, eps=eps, tol=1e-6, max_boxes=16384, master="interior", whiten=True,
        metric_hessian_bounds=lambda l, h, c: box_hessian_bounds(model_name, x, l, h, metric=c),
    )
    sec = time.perf_counter() - t0
    val, where = interior._rescore(mod.features, x, r["weights"], mod.grid(lo_v, hi_v, atoms, 100_000), local_det)
    lo_log, hi_log = float(r["lower"]), float(r["upper"])
    lo_exp = math.exp(lo_log) if math.isfinite(lo_log) else 0.0
    hi_exp = math.exp(hi_log) if math.isfinite(hi_log) else float("inf")
    contains = bool(lo_exp <= ref <= hi_exp)
    match = bool(contains and r["reason"] == "certified")
    print(json.dumps({
        "mode": mode, "model": f"{'MM (§231)' if kind == 'mm' else 'Exp (§235)'}",
        "interval": [lo_v, hi_v], "eps": eps, "grid": f"1/{n}" if kind == "mm" else "1/1000",
        "boxes": int(r["boxes"]), "rounds": int(r["rounds"]), "seconds": sec,
        "reason": str(r["reason"]), "lower_exp": lo_exp, "upper_exp": hi_exp,
        "rescore": val, "published_minus_rescore": ref - val,
        "minimizing_param": where, "published": ref,
        "contains_published": contains, "verdict": "MATCH" if match else "NO MATCH",
    }, allow_nan=False))


def _write_summary(env: dict, rows: list[dict]) -> None:
    lines = [
        "# P9 box continuum certificates: log-parameters (§281) vs original parameters (§206, #1960)", "",
        f"Environment: `{env}`",
        "Command: `.venv\\Scripts\\python.exe reports/p9-box-log/run.py` (`eps=0.005` + one extra `Exp (§235) [1.0, 20.0]` log row at `eps=0.001`, `tol=1e-6`, `max_boxes=16384`, `master=\"interior\"`, `whiten=True`, 600 s/row)",
        "Note: the two `old` Exp TIMEOUT rows were measured single-threaded under the 600 s cap; #1906 measured them under other host/thread settings.", "",
        "| Model | Interval | Mode | eps | Grid | Boxes | Rounds | Seconds | [exp(L), exp(U)] | Rescore (100k) | Published | Pub - Rescore | Verdict |",
        "|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in rows:
        ep = r.get("eps", 0.005)
        if "lower_exp" in r:
            diff = r.get("published_minus_rescore", r["published"] - r["rescore"])
            lines.append(
                f"| {r['model']} | {r['interval']} | {r['mode']} | {ep:g} | {r['grid']} | {r['boxes']} | {r['rounds']} | "
                f"{r['seconds']:.2f} | [{r['lower_exp']:.6f}, {r['upper_exp']:.6f}] | {r['rescore']:.9f} | "
                f"{r['published']:.9f} | {diff:+.6e} | {r['verdict']} |"
            )
        else:
            lines.append(f"| {r['model']} | {r['interval']} | {r['mode']} | {ep:g} | {r['grid']} | — | — | {r['seconds']:.2f} | — | — | — | — | {r['verdict']} |")
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cases = {
        "mm": _load("reports/p9-mm-maximin-exit/bench.py", "mm_bench").CASES,
        "exp": _load("reports/p9-expdecay-maximin-exit/bench.py", "exp_bench").CASES,
    }
    jobs = [(mode, kind, idx, 0.005) for kind in ("mm", "exp") for idx in range(3) for mode in ("log", "old")]
    jobs.append(("log", "exp", 1, 0.001))
    rows = []
    for mode, kind, idx, eps in jobs:
        lo_v, hi_v = cases[kind][idx][:2]
        t0 = time.monotonic()
        try:
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), mode, kind, str(idx), str(eps)],
                               capture_output=True, text=True, timeout=600)
            if p.returncode:
                rows.append({"mode": mode, "model": f"{'MM (§231)' if kind == 'mm' else 'Exp (§235)'}",
                             "interval": [lo_v, hi_v], "eps": eps, "grid": "—", "seconds": time.monotonic() - t0,
                             "reason": "error", "verdict": "FAIL", "error": p.stderr.strip().splitlines()[-1]})
            else:
                rows.append(json.loads(p.stdout))
        except subprocess.TimeoutExpired:
            rows.append({"mode": mode, "model": f"{'MM (§231)' if kind == 'mm' else 'Exp (§235)'}",
                         "interval": [lo_v, hi_v], "eps": eps, "grid": "—", "seconds": time.monotonic() - t0,
                         "reason": "timeout_600s", "verdict": "TIMEOUT"})
        print(json.dumps(rows[-1]), flush=True)
    env = {"cpu": platform.processor(), "python": platform.python_version(),
           "torch": torch.__version__, "threads": 1}
    (ROOT / "results.json").write_text(json.dumps({"environment": env, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    _write_summary(env, rows)


if __name__ == "__main__":
    if len(sys.argv) in (4, 5):
        _run_row(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) == 5 else 0.005)
    else:
        main()
