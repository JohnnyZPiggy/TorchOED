"""P16 W95 / S RQ2: §320 (betting) doubling rule on P16-C2/C3 (#2257).

Reuses stage-1 posterior, case builders, menu, step=5, default starts,
alpha=0.05, seeds 0..4, and CRN seed rule (7_000_000 + seed) from #2243
(`reports/p16-mass-certificate-betting/run.py`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import graph_mass_allocation


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BET = _load_mod(
    "p16_betting_run", REPO / "reports" / "p16-mass-certificate-betting" / "run.py"
)

ROOT = Path(__file__).resolve().parent
CASE_IDS = ("P16-C2", "P16-C3")
SEEDS = (0, 1, 2, 3, 4)
EPSILONS = (0.05, 0.02)
DRAWS = 400
ALPHA = 0.05
STEP = 5
WALL_CAP_S = 1800.0


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def _cpu_model() -> str:
    return _BET._cpu_model()


def _run_one(args: tuple) -> dict:
    cid, q, n, sigma_list, order, cands_list, seed, eps = args
    torch.set_num_threads(1)
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    cands, pi, weight_means, weight_covs, sigma, menu, n2, phi = _BET._stage1_posterior(
        cid, q, n, sigma_list, order, cands_list, seed
    )
    crn_seed = 7_000_000 + seed
    r = graph_mass_allocation(
        cands, pi, weight_means, weight_covs, sigma, menu, n2,
        phi=phi, starts=None, draws=DRAWS, step=STEP,
        generator=torch.Generator().manual_seed(crn_seed),
        alpha=ALPHA, epsilon=eps, cs="betting",
    )
    wall_s = time.perf_counter() - t_wall0
    cpu_s = time.process_time() - t_cpu0
    return {
        "case": cid,
        "seed": seed,
        "crn_seed": crn_seed,
        "epsilon": eps,
        "draws_used": int(r["draws_used"]),
        "certified": bool(r["certified"]),
        "regret_bound": float(r["regret_bound"]),
        "envelope_size": int(r["envelope_size"]),
        "value": float(r["value"]),
        "se": float(r["se"]),
        "evaluated": int(r["evaluated"]),
        "counts": [int(x) for x in r["counts"].tolist()],
        "seconds": round(wall_s, 4),
        "cpu_seconds": round(cpu_s, 4),
    }


def _summarize(rows: list[dict], not_run_eps: list[float]) -> tuple[dict, dict]:
    per_case: dict[str, dict] = {}
    for cid in CASE_IDS:
        by_eps: dict[str, dict] = {}
        for eps in EPSILONS:
            erows = [r for r in rows if r["case"] == cid and r["epsilon"] == eps]
            if not erows:
                by_eps[str(eps)] = {"status": "NOT_RUN", "k": 0}
                continue
            ds = [r["draws_used"] for r in erows]
            gs = [r["regret_bound"] for r in erows]
            certs = [r["certified"] for r in erows]
            by_eps[str(eps)] = {
                "status": "RUN",
                "k": len(erows),
                "certified_count": sum(certs),
                "median_draws_used": float(statistics.median(ds)),
                "max_draws_used": int(max(ds)),
                "median_regret_bound": float(statistics.median(gs)),
                "max_regret_bound": float(max(gs)),
                "wall_seconds_sum": round(sum(r["seconds"] for r in erows), 3),
                "cpu_seconds_sum": round(sum(r["cpu_seconds"] for r in erows), 3),
            }
        per_case[cid] = by_eps

    c1_per = {
        cid: per_case[cid]["0.05"].get("certified_count", 0) >= 4
        for cid in CASE_IDS
    }
    c2_per = {
        cid: per_case[cid]["0.05"].get("median_draws_used", float("inf")) <= 1600.0
        for cid in CASE_IDS
    }
    preds = {
        "C1'": {
            "description": "at eps=0.05, >= 4 of 5 seeds are certified in each of C2 and C3",
            "per_case": c1_per,
            "verdict": "HIT" if all(c1_per.values()) else "MISS",
        },
        "C2'": {
            "description": "at eps=0.05, median draws_used <= 1600 in both C2 and C3",
            "per_case": c2_per,
            "verdict": "HIT" if all(c2_per.values()) else "MISS",
        },
    }
    if not_run_eps:
        preds["not_run_epsilons"] = not_run_eps
    return per_case, preds


def _write_summary(payload: dict) -> None:
    m = payload["meta"]
    lines = [
        "# P16 W95: §320 Betting Doubling Rule on P16-C2 and P16-C3 (#2257)",
        "",
        f"- **Library SHA:** `{m['git_sha']}`",
        f"- **Host CPU:** {m['cpu']}",
        f"- **Platform / Python / Torch:** {m['platform']} · Python {m['python']} · torch `{m['torch']}`",
        f"- **Workers:** {m['workers']} (`torch.set_num_threads(1)` per worker)",
        f"- **Total wall time:** {m['wall_seconds']:.2f} s",
        f"- **Summed CPU seconds (workers):** {m['cpu_seconds_sum']:.2f} s",
        f"- **Parameters:** `draws={DRAWS}`, `alpha={ALPHA}`, `step={STEP}`, `cs=\"betting\"`, cap `400*2^6`, seeds `0..4`, CRN `7_000_000 + seed`.",
        "- **Bernstein reference:** not re-run; see #2251 (`reports/p16-mass-certificate-betting/`) for D = 400.",
        "",
        "## Per-case summary",
        "",
        "| Case | ε | k | Certified | Median `draws_used` | Max `draws_used` | Median `regret_bound` | Max `regret_bound` | Sum wall (s) | Sum CPU (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid in CASE_IDS:
        for eps in EPSILONS:
            s = payload["summary"][cid][str(eps)]
            if s["status"] == "NOT_RUN":
                lines.append(f"| {cid} | {eps} | 0 | NOT_RUN | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| {cid} | {eps} | {s['k']} | {s['certified_count']}/{s['k']} "
                    f"| {s['median_draws_used']:.0f} | {s['max_draws_used']} "
                    f"| {s['median_regret_bound']:.6f} | {s['max_regret_bound']:.6f} "
                    f"| {s['wall_seconds_sum']:.2f} | {s['cpu_seconds_sum']:.2f} |"
                )
    lines += [
        "",
        "## Pre-registered predictions",
        "",
    ]
    for k in ("C1'", "C2'"):
        p = payload["predictions"][k]
        detail = ", ".join(f"{c}={v}" for c, v in p["per_case"].items())
        lines.append(f"- **{k}:** **{p['verdict']}** — {p['description']} ({detail}).")
    if payload["predictions"].get("not_run_epsilons"):
        lines.append(
            f"- **NOT_RUN epsilons (time cap):** {payload['predictions']['not_run_epsilons']}"
        )
    lines += [
        "",
        "## Per-seed results",
        "",
        "| Case | Seed | ε | Certified | `draws_used` | `regret_bound` | Wall (s) | CPU (s) |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in sorted(payload["rows"], key=lambda x: (x["case"], x["epsilon"], x["seed"])):
        lines.append(
            f"| {r['case']} | {r['seed']} | {r['epsilon']} | {r['certified']} "
            f"| {r['draws_used']} | {r['regret_bound']:.6f} | {r['seconds']:.2f} | {r['cpu_seconds']:.2f} |"
        )
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    workers = min(8, os.cpu_count() or 1)
    by_id = {c["id"]: c for c in p16_cases()}
    rows: list[dict] = []
    not_run_eps: list[float] = []

    for eps in EPSILONS:
        elapsed = time.perf_counter() - t0
        if eps != EPSILONS[0] and elapsed >= WALL_CAP_S:
            not_run_eps.append(eps)
            continue
        tasks = []
        for cid in CASE_IDS:
            c = by_id[cid]
            q, n = int(c["q"]), int(c["budget_n"])
            sigma_list = [float(x) for x in c["sigma"].to(torch.float64).tolist()]
            order = [int(x) for x in c["topological_order"]]
            cands_list = torch.stack([x["adj"].bool() for x in c["candidates"]], dim=0).tolist()
            for seed in SEEDS:
                tasks.append((cid, q, n, sigma_list, order, cands_list, seed, eps))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_run_one, tasks):
                rows.append(r)
                print(
                    f"{r['case']} seed={r['seed']} eps={r['epsilon']} "
                    f"cert={r['certified']} draws={r['draws_used']} "
                    f"regret={r['regret_bound']:.6f} wall={r['seconds']:.2f}s cpu={r['cpu_seconds']:.2f}s",
                    flush=True,
                )

    wall_total = time.perf_counter() - t0
    cpu_sum = sum(r["cpu_seconds"] for r in rows)
    summary, preds = _summarize(rows, not_run_eps)
    payload = {
        "meta": {
            "issue": 2257,
            "git_sha": _git_sha(),
            "cpu": _cpu_model(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "workers": workers,
            "wall_seconds": round(wall_total, 3),
            "cpu_seconds_sum": round(cpu_sum, 3),
            "draws": DRAWS,
            "alpha": ALPHA,
            "step": STEP,
            "cs": "betting",
            "seeds": list(SEEDS),
            "epsilons": list(EPSILONS),
        },
        "summary": summary,
        "predictions": preds,
        "rows": rows,
    }
    (ROOT / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_summary(payload)
    c1v, c2v = preds["C1'"]["verdict"], preds["C2'"]["verdict"]
    print(f"DONE wall={wall_total:.2f}s cpu_sum={cpu_sum:.2f}s C1'={c1v} C2'={c2v}", flush=True)


def assemble_from_stdout(log_path: Path, wall_elapsed: float) -> dict:
    """Assemble partial results.json from worker stdout after a manual stop."""
    import re

    pat = re.compile(
        r"^(?P<case>P16-C[23]) seed=(?P<seed>\d+) eps=(?P<eps>[\d.]+) "
        r"cert=(?P<cert>True|False) draws=(?P<draws>\d+) "
        r"regret=(?P<regret>[\d.]+) wall=(?P<wall>[\d.]+)s cpu=(?P<cpu>[\d.]+)s$"
    )
    rows: list[dict] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            seed = int(m.group("seed"))
            rows.append({
                "case": m.group("case"),
                "seed": seed,
                "crn_seed": 7_000_000 + seed,
                "epsilon": float(m.group("eps")),
                "draws_used": int(m.group("draws")),
                "certified": m.group("cert") == "True",
                "regret_bound": float(m.group("regret")),
                "seconds": float(m.group("wall")),
                "cpu_seconds": float(m.group("cpu")),
            })
    summary, preds = _summarize(rows, [])
    for cid in CASE_IDS:
        for eps in EPSILONS:
            s = summary[cid][str(eps)]
            if s["k"] == 0:
                s["note"] = "30-min wall cap reached"
            elif s["k"] < len(SEEDS):
                s["status"] = "PARTIAL_NOT_RUN_CAP"
    missing = [
        f"{cid} seed={s} eps={e}"
        for cid in CASE_IDS
        for e in EPSILONS
        for s in SEEDS
        if not any(r["case"] == cid and r["seed"] == s and r["epsilon"] == e for r in rows)
    ]
    if missing:
        preds["not_run_due_to_wall_cap"] = missing
    return {
        "meta": {
            "issue": 2257,
            "git_sha": _git_sha(),
            "cpu": _cpu_model(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "workers": min(8, os.cpu_count() or 1),
            "wall_seconds_cap": WALL_CAP_S,
            "wall_seconds_elapsed_at_stop": wall_elapsed,
            "cpu_seconds_sum_completed": round(sum(r["cpu_seconds"] for r in rows), 3),
            "draws": DRAWS,
            "alpha": ALPHA,
            "step": STEP,
            "cs": "betting",
            "seeds": list(SEEDS),
            "epsilons": list(EPSILONS),
            "note": (
                "Assembled from worker stdout after a manual stop; "
                f"cap exceeded by {wall_elapsed - WALL_CAP_S:.0f} s."
            ),
        },
        "summary": summary,
        "predictions": preds,
        "rows": rows,
    }


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--assemble":
        out = assemble_from_stdout(Path(sys.argv[2]), float(sys.argv[3]))
        (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    else:
        main()
