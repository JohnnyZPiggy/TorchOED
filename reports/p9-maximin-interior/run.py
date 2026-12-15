"""Rerun published §235 and §231 maximin cases with maximin_design(..., method="interior"), issue #1882."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import platform
import time

import torch
from torchoed import maximin_design

ROOT, DT = Path(__file__).resolve().parent, torch.float64
REPO = ROOT.parents[1]


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _old_finite(rel: str) -> dict[tuple[float, float], dict]:
    data = json.loads((REPO / rel).read_text(encoding="utf-8"))
    return {tuple(r["interval"]): r for r in data["rows"] if r["method"] == "finite"}


def main() -> None:
    torch.set_num_threads(1)
    specs = [
        ("exp_decay (§235)", _load("reports/p9-expdecay-maximin-exit/bench.py", "exp_bench"),
         _old_finite("reports/p9-expdecay-maximin-exit/results.json"), True),
        ("michaelis_menten (§231)", _load("reports/p9-mm-maximin-exit/bench.py", "mm_bench"),
         _old_finite("reports/p9-mm-maximin-exit/results.json"), False),
    ]
    rows = []
    for label, mod, old_map, is_exp in specs:
        for lo, hi, pts, _, atoms, _, ref, *_ in mod.CASES:
            base = torch.arange(0 if is_exp else 1, 1001, dtype=DT) / 1000
            x = torch.cat((base, torch.tensor(pts, dtype=DT))).unique()
            F = mod.features(x, mod.grid(lo, hi, atoms, 200))
            t0 = time.perf_counter()
            r = maximin_design(F, "D", tol=1e-6, method="interior")
            sec = time.perf_counter() - t0
            val, where = mod.rescore(x, r["weights"], mod.grid(lo, hi, atoms, 100_000))
            verdict, fine = ("MATCH" if val >= ref - 1e-3 else "NO MATCH"), None
            if val > ref + 1e-9:
                fine = mod.rescore(x, r["weights"], mod.grid(lo, hi, atoms, 200_000))[0] if is_exp else None
                verdict = "FAIL (bug)" if (not is_exp or fine > ref + 1e-9) else "GRID RESOLUTION"
            old = old_map[(lo, hi)]
            rows.append({
                "model": label, "interval": [lo, hi], "seconds": sec,
                "iterations": int(r["iterations"]), "reason": str(r["reason"]),
                "ratio_bound": float(r["ratio_bound"]),
                "worst_efficiency_lower": float(r["worst_efficiency_lower"]),
                "rescore": val, "minimizing_param": where, "refined_rescore": fine,
                "published": ref, "verdict": verdict,
                "old_finite_seconds": float(old["seconds"]), "old_finite_verdict": str(old["verdict"]),
            })
    env = {"cpu": platform.processor(), "python": platform.python_version(),
           "torch": torch.__version__, "threads": torch.get_num_threads()}
    (ROOT / "results.json").write_text(
        json.dumps({"environment": env, "rows": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        '# P9 published maximin cases with `method="interior"` (§235, §231, #1882)', "",
        f"Environment: `{env}`  ",
        r"Command: `.venv\Scripts\python.exe reports/p9-maximin-interior/run.py`", "",
        "Note: `ratio_bound` and `worst_efficiency_lower` certify optimality on the **200-point finite scenario grid** only; "
        "the continuum efficiency column is a dense 100,000-point rescore, not a continuum lower bound.", "",
        "| Model | Interval | Seconds | Iter | Ratio bound | Rescore (100k) | Min param | Published | Verdict | Old finite (s / verdict) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        *(f"| {r['model']} | {r['interval']} | {r['seconds']:.3f} | {r['iterations']} | "
          f"{r['ratio_bound']:.9f} | {r['rescore']:.9f} | {r['minimizing_param']:.6g} | "
          f"{r['published']:.9f} | {r['verdict']} | {r['old_finite_seconds']:.1f} / {r['old_finite_verdict']} |"
          for r in rows),
    ]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
