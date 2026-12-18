"""Restricted intermediate scans prototype for S1-M1/M2 maximin D/A (Issue #2126)."""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.s1.cases import digest, load_case
import torchoed.solvers.interior_point as ip_mod
import torchoed.solvers.maximin as maximin_mod
from torchoed import maximin_certificate, maximin_design
from torchoed.certificates.robust import _maximin_evaluate

OUT_DIR = Path(__file__).resolve().parent


def _active_set_restricted(
    F: torch.Tensor,
    criterion: str,
    B: torch.Tensor | None,
    local: torch.Tensor,
    bounds: torch.Tensor,
    init_support: torch.Tensor,
    solve_sub: Callable[[torch.Tensor, float], dict],
    tol: float,
    *,
    n0: int = 200,
    add: int = 200,
    rounds: int = 40,
    scan: str = "float64",
    screen: bool = False,
    c: float = 0.9,
    trace: list[dict] | None = None,
) -> dict[str, torch.Tensor | float | int | str]:
    """Copy of _maximin_active_set with restricted intermediate scans on the unscreened path."""
    _, m, p = F.shape
    dev = F.device
    S = torch.cat((
        torch.linspace(0, m - 1, min(n0, m), device=dev).round().long(),
        init_support.to(device=dev, dtype=torch.long),
    )).unique()
    gen = torch.Generator().manual_seed(0)
    while len(S) < m:
        u = F.new_full((len(S),), 1.0 / len(S))
        if not bool((torch.linalg.cholesky_ex(torch.einsum("kmi,m,kmj->kij", F[:, S], u, F[:, S])).info != 0).any()):
            break
        S = torch.cat((S, torch.randint(0, m, (min(n0, m),), generator=gen).to(device=dev))).unique()

    R: torch.Tensor | None = None
    best, total_iters = None, 0
    for _ in range(rounds):
        t_sub0 = time.perf_counter()
        sol = solve_sub(F[:, S], tol * 0.3)
        sub_sec = time.perf_counter() - t_sub0
        total_iters += int(sol["iterations"])
        ws, lam = sol["weights"], sol["lam"]
        w = torch.zeros(m, dtype=F.dtype, device=dev)
        w[S] = ws

        if R is None:
            t_ev0 = time.perf_counter()
            sens, cert = _maximin_evaluate(F, w, criterion, B, lam, local, bounds, scan=scan)
            ev_sec = time.perf_counter() - t_ev0
            h = (lam[:, None] * sens / (p if criterion == "D" else local[:, None])).sum(0)
            thresh = 1.0 if criterion == "D" else float((lam * cert["scenario_values"] / local).sum())
            rb = cert["ratio_bound"]
            if trace is not None:
                trace.append({
                    "kind": "full",
                    "len_R": int(m),
                    "evaluate_seconds": ev_sec,
                    "sub_solve_seconds": sub_sec,
                    "ratio_bound": float(rb),
                })
            cand = dict(
                weights=w, lam=lam.clone(), worst_efficiency_lower=cert["worst_efficiency_lower"],
                ratio_bound=rb, iterations=total_iters, temperature=0.0, reason="max_iter",
            )
            if best is None or rb > float(best["ratio_bound"]):
                best = cand
            if rb >= 1.0 - tol:
                return {**cand, "reason": "certified"}
            did_full = True
        else:
            t_ev0 = time.perf_counter()
            sens_r, cert_r = _maximin_evaluate(F[:, R], w[R], criterion, B, lam, local, bounds, scan=scan)
            ev_sec = time.perf_counter() - t_ev0
            h = torch.full((m,), float("-inf"), dtype=F.dtype, device=dev)
            h[R] = (lam[:, None] * sens_r / (p if criterion == "D" else local[:, None])).sum(0)
            thresh = 1.0 if criterion == "D" else float((lam * cert_r["scenario_values"] / local).sum())
            rb_r = cert_r["ratio_bound"]
            if trace is not None:
                trace.append({
                    "kind": "restricted",
                    "len_R": int(len(R)),
                    "evaluate_seconds": ev_sec,
                    "sub_solve_seconds": sub_sec,
                    "ratio_bound": float(rb_r),
                })
            did_full = False
            if rb_r >= 1.0 - tol:
                t_ev1 = time.perf_counter()
                sens, cert = _maximin_evaluate(F, w, criterion, B, lam, local, bounds, scan=scan)
                ev_sec_full = time.perf_counter() - t_ev1
                h = (lam[:, None] * sens / (p if criterion == "D" else local[:, None])).sum(0)
                thresh = 1.0 if criterion == "D" else float((lam * cert["scenario_values"] / local).sum())
                rb = cert["ratio_bound"]
                if trace is not None:
                    trace.append({
                        "kind": "full",
                        "len_R": int(m),
                        "evaluate_seconds": ev_sec_full,
                        "sub_solve_seconds": 0.0,
                        "ratio_bound": float(rb),
                    })
                cand = dict(
                    weights=w, lam=lam.clone(), worst_efficiency_lower=cert["worst_efficiency_lower"],
                    ratio_bound=rb, iterations=total_iters, temperature=0.0, reason="max_iter",
                )
                if best is None or rb > float(best["ratio_bound"]):
                    best = cand
                if rb >= 1.0 - tol:
                    return {**cand, "reason": "certified"}
                did_full = True

        keep = S[ws > 1e-9]
        pk = torch.nonzero((h[1:-1] >= h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > thresh)).flatten() + 1
        pk_top = pk[h[pk].argsort(descending=True)[:add]]
        v = h.topk(min(add * 5, m)).indices
        add_idx = torch.cat((pk_top, v[h[v] > thresh]))[:add] if len(pk_top) < add else pk_top
        S_new = torch.cat((keep, add_idx)).unique()
        if did_full:
            R = torch.cat((torch.nonzero(h >= c * thresh).flatten(), S_new)).unique()
        else:
            R = torch.cat((R, S_new)).unique()
        if len(S_new) == len(S) and bool((S_new == S).all()):
            break
        S = S_new

    if best is None:
        sens, cert = _maximin_evaluate(F, w, criterion, B, lam, local, bounds, scan=scan)
        best = dict(
            weights=w, lam=lam.clone(), worst_efficiency_lower=cert["worst_efficiency_lower"],
            ratio_bound=cert["ratio_bound"], iterations=total_iters, temperature=0.0, reason="max_iter",
        )
    return {**best, "iterations": total_iters, "reason": "max_iter"}


def _run_worker(case_id: str, crit: str, config: str, pt_path: str, expected_sha: str) -> dict:
    torch.set_num_threads(1)
    F = torch.load(pt_path, weights_only=True)
    actual_sha = digest(F)
    assert actual_sha == expected_sha, f"SHA mismatch for {case_id}: {actual_sha} != {expected_sha}"

    trace: list[dict] = []
    if config == "main":
        orig_eval = ip_mod._maximin_evaluate
        def _wrapped_eval(F_in, w_in, criterion, B, lam, local, bounds, scan="float64"):
            t0 = time.perf_counter()
            out = orig_eval(F_in, w_in, criterion, B, lam, local, bounds, scan=scan)
            ev_s = time.perf_counter() - t0
            trace.append({
                "kind": "full",
                "len_R": int(F_in.shape[1]),
                "evaluate_seconds": ev_s,
                "sub_solve_seconds": None,
                "ratio_bound": float(out[1]["ratio_bound"]),
            })
            return out
        ip_mod._maximin_evaluate = _wrapped_eval
    else:
        c = float(config.split("=")[1])
        maximin_mod._maximin_active_set = functools.partial(_active_set_restricted, c=c, trace=trace)

    t0 = time.perf_counter()
    res = maximin_design(F, crit, method="interior")
    wall = time.perf_counter() - t0

    cert_diff = None
    if config != "main":
        fresh = maximin_certificate(F, res["weights"], crit, lam=res["lam"])
        cert_diff = abs(float(res["ratio_bound"]) - float(fresh["ratio_bound"]))
        assert cert_diff <= 1e-12, f"Certificate mismatch: {cert_diff}"

    full_scans = sum(1 for r in trace if r["kind"] == "full")
    eval_sec = sum(r["evaluate_seconds"] for r in trace)
    return {
        "case": case_id,
        "criterion": crit,
        "config": config,
        "sha256": actual_sha,
        "wall_seconds": wall,
        "within_300s_cap": wall <= 300.0,
        "rounds": len(trace),
        "full_scans": full_scans,
        "evaluate_seconds": eval_sec,
        "ratio_bound": float(res["ratio_bound"]),
        "reason": str(res["reason"]),
        "pass": res["reason"] == "certified",
        "fresh_cert_diff": cert_diff,
        "trace": trace,
    }


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _write_summary(data: dict) -> None:
    hdr = data["header"]
    rows = data["rows"]
    lookup = {(r["case"], r["criterion"], r["config"]): r for r in rows}

    m2_d_main = lookup[("S1-M2", "D", "main")]["wall_seconds"]
    m2_a_main = lookup[("S1-M2", "A", "main")]["wall_seconds"]

    p1_c = None
    for cfg in ("restricted c=0.9", "restricted c=0.5"):
        r_d = lookup[("S1-M2", "D", cfg)]
        if r_d["pass"] and r_d["wall_seconds"] <= 0.8 * m2_d_main:
            p1_c = cfg
            break
    p1 = "HIT" if p1_c is not None else "MISS"
    p2 = "MISS"
    if p1_c is not None:
        r_a = lookup[("S1-M2", "A", p1_c)]
        if r_a["pass"] and r_a["wall_seconds"] <= 0.9 * m2_a_main:
            p2 = "HIT"
    p3 = "HIT" if all(
        r["full_scans"] <= 2 for r in rows if r["config"] != "main"
    ) else "MISS"

    lines = [
        "# S1 Maximin Restricted Intermediate Scans (#2126)",
        "",
        f"- **CPU:** {hdr['cpu_model']}",
        f"- **OS:** {hdr['os']}",
        f"- **Python / PyTorch:** {hdr['python']} / {hdr['torch']} (`threads=1`, `float64`)",
        f"- **Library SHA:** `{hdr['library_sha']}`",
        f"- **Total wall:** {hdr['total_wall_seconds']:.2f} s",
        f"- **S1-M1 SHA-256:** `{hdr['input_sha256']['S1-M1']}`",
        f"- **S1-M2 SHA-256:** `{hdr['input_sha256']['S1-M2']}`",
        f"- **Note:** {hdr['host_note']}",
        "",
        "## `benchmarks/s1/cases.py --check`",
        "```text",
        hdr["cases_check_output"].strip(),
        "```",
        "",
        "## Results",
        "",
        "| Case | Crit | Config | Wall (s) | Ratio vs main | Rounds | Full scans | Eval (s) | `ratio_bound` | Reason | PASS | Fresh cert diff |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in rows:
        base_w = lookup[(r["case"], r["criterion"], "main")]["wall_seconds"]
        rel = r["wall_seconds"] / base_w
        cd = "—" if r["fresh_cert_diff"] is None else f"{r['fresh_cert_diff']:.2e}"
        lines.append(
            f"| {r['case']} | {r['criterion']} | {r['config']} | {r['wall_seconds']:.2f} | {rel:.3f}× | "
            f"{r['rounds']} | {r['full_scans']} | {r['evaluate_seconds']:.2f} | {r['ratio_bound']:.8f} | "
            f"{r['reason']} | {'PASS' if r['pass'] else 'FAIL'} | {cd} |"
        )

    lines.extend(["", "## Per-round tables (S1-M2)", ""])
    for crit in ("D", "A"):
        for cfg in ("main", "restricted c=0.9", "restricted c=0.5"):
            r = lookup[("S1-M2", crit, cfg)]
            lines.extend([
                f"### S1-M2 {crit} — {cfg}",
                "| Step | Kind | `len(R)` | Eval (s) | Sub-solve (s) | `ratio_bound` |",
                "|---:|---|---:|---:|---:|---:|",
            ])
            for idx, t in enumerate(r["trace"][:8], 1):
                sub_s = "—" if t["sub_solve_seconds"] is None else f"{t['sub_solve_seconds']:.2f}"
                lines.append(
                    f"| {idx} | {t['kind']} | {t['len_R']} | {t['evaluate_seconds']:.2f} | {sub_s} | {t['ratio_bound']:.8f} |"
                )
            lines.append("")

    lines.extend([
        "## Predictions",
        f"- **P1** (some `c` gives S1-M2 D wall ≤ 0.8× `main`, certified): **{p1}**",
        f"- **P2** (the same `c` gives S1-M2 A wall ≤ 0.9× `main`, certified): **{p2}**",
        f"- **P3** (no prototype row needs more than 2 full scans): **{p3}**",
        "",
        "## Where the remaining time goes",
        (
            f"On S1-M2 D, `main` spends {lookup[('S1-M2', 'D', 'main')]['evaluate_seconds']:.2f} s of "
            f"{m2_d_main:.2f} s in `_maximin_evaluate` scans; restricted scans cut evaluation time to "
            f"{lookup[('S1-M2', 'D', 'restricted c=0.9')]['evaluate_seconds']:.2f} s (`c=0.9`) and "
            f"{lookup[('S1-M2', 'D', 'restricted c=0.5')]['evaluate_seconds']:.2f} s (`c=0.5`), leaving "
            "local-optimum solves and active-set interior-point sub-solves as the dominant remaining cost. "
            f"On S1-M2 A, `main` spends only {lookup[('S1-M2', 'A', 'main')]['evaluate_seconds']:.2f} s of "
            f"{m2_a_main:.2f} s in scans, so local-optimum solves dominate wall time regardless of `c`."
        ),
        "",
    ])
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--case", type=str)
    ap.add_argument("--crit", type=str)
    ap.add_argument("--config", type=str)
    ap.add_argument("--pt", type=str)
    ap.add_argument("--sha", type=str)
    args = ap.parse_args()

    if args.worker:
        out = _run_worker(args.case, args.crit, args.config, args.pt, args.sha)
        print(json.dumps(out))
        return

    t_all0 = time.perf_counter()
    torch.set_num_threads(1)

    chk = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "s1" / "cases.py"), "--check"],
        capture_output=True, text=True, check=False,
    )
    cases_check_out = (chk.stdout + chk.stderr).strip()

    lib_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
    ).strip()

    scratch_dir = Path.home() / "sae-runs" / "2126"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    pt_paths: dict[str, str] = {}
    input_shas: dict[str, str] = {}
    for cid in ("S1-M1", "S1-M2"):
        F = load_case(cid)
        sha = digest(F)
        p = scratch_dir / f"{cid}.pt"
        torch.save(F, p)
        pt_paths[cid] = str(p)
        input_shas[cid] = sha

    rows = []
    for cid in ("S1-M1", "S1-M2"):
        for crit in ("D", "A"):
            for cfg in ("main", "restricted c=0.9", "restricted c=0.5"):
                t_sub0 = time.perf_counter()
                proc = subprocess.run(
                    [
                        sys.executable, str(Path(__file__).resolve()),
                        "--worker", "--case", cid, "--crit", crit,
                        "--config", cfg, "--pt", pt_paths[cid], "--sha", input_shas[cid],
                    ],
                    capture_output=True, text=True, timeout=420, check=True,
                )
                sub_wall = time.perf_counter() - t_sub0
                row = json.loads(proc.stdout.strip().splitlines()[-1])
                row["subprocess_wall_seconds"] = sub_wall
                rows.append(row)
                print(
                    f"{cid} {crit} {cfg}: wall={row['wall_seconds']:.2f}s (sub={sub_wall:.2f}s) "
                    f"full_scans={row['full_scans']} eval={row['evaluate_seconds']:.2f}s "
                    f"reason={row['reason']}",
                    flush=True,
                )

    total_wall = time.perf_counter() - t_all0
    data = {
        "header": {
            "cpu_model": _cpu_model(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "library_sha": lib_sha,
            "cases_check_output": cases_check_out,
            "input_sha256": input_shas,
            "host_note": (
                "host-local inputs (AMD AVX2 `torch.exp` 1-ULP difference from the frozen Linux x86-64 hashes); "
                "all configurations use the same bytes; no absolute comparison with #2097/#2112"
            ),
            "total_wall_seconds": total_wall,
        },
        "rows": rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _write_summary(data)
    print(f"Done in {total_wall:.2f}s")


if __name__ == "__main__":
    main()
