"""P16 W95 / S RQ2: §318 (bernstein) vs §320 (betting) certificate report (#2243).

Uses the same case builders, stage-1 data, posterior, menu, step=5, default
starts, seeds/k, and CRN seed rule (7_000_000 + seed) as #2227
(`reports/p16-mass-certificate/run.py`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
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
from torchoed.causal import graph_mass_allocation, graph_posterior


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BASE = _load_mod("p16_posterior_rate_run", REPO / "reports" / "p16-posterior-rate" / "run.py")
_JBC = _load_mod("p16_joint_bc_run", REPO / "reports" / "p16-joint-bc" / "run.py")

ROOT, DT = Path(__file__).resolve().parent, torch.float64
CASE_IDS = ("P16-C1", "P16-C2", "P16-C3", "P16-C5")
DEFAULT_K = {"P16-C1": 20, "P16-C2": 5, "P16-C3": 5, "P16-C5": 5}
DEFAULT_RUN2_CASES = ("P16-C1", "P16-C5")
CSS = ("bernstein", "betting")


def _stage1_posterior(
    cid: str,
    q: int,
    n: int,
    sigma_list: list[float],
    order: list[int],
    cands_list: list[list[list[bool]]],
    seed: int,
):
    sigma = torch.tensor(sigma_list, dtype=DT)
    cands = torch.tensor(cands_list, dtype=torch.bool)
    true_adj, K = cands[0], int(cands.shape[0])
    menu = [()] + [(j,) for j in range(q)]
    phi = "tanh" if cid == "P16-C5" else "identity"
    prior = torch.full((K,), 1.0 / K, dtype=DT)
    n1, n2 = n // 2, n - (n // 2)

    W_true = torch.zeros((q, q), dtype=DT)
    W_true[true_adj] = torch.randn(
        int(true_adj.sum().item()), generator=torch.Generator().manual_seed(seed), dtype=DT
    )
    Z = torch.randn((n, q), generator=torch.Generator().manual_seed(10_000 + seed), dtype=DT)
    T1 = [()] * n1
    X1 = _BASE._sample_from_noise(W_true, sigma, order, T1, Z[:n1], phi)
    pi = graph_posterior(X1, T1, cands, sigma, tau=1.0, phi=phi, prior=prior)["posterior"]
    node_posts = _JBC._node_posteriors(X1, T1, cands, sigma, tau=1.0, phi=phi)

    weight_means = torch.zeros((K, q, q), dtype=DT)
    weight_covs = []
    for a in range(K):
        blocks = []
        for j, (pa, mu, S, _sqrt) in enumerate(node_posts[a]):
            k = int(pa.numel())
            if k > 0:
                weight_means[a, j, pa] = mu
                blocks.append(S)
        e_a = sum(int(b.shape[0]) for b in blocks)
        cov = torch.zeros((e_a, e_a), dtype=DT)
        off = 0
        for b in blocks:
            k = int(b.shape[0])
            cov[off:off + k, off:off + k] = b
            off += k
        weight_covs.append(cov)
    return cands, pi, weight_means, weight_covs, sigma, menu, n2, phi


def _run_seed(args: tuple) -> dict:
    cid, q, n, sigma_list, order, cands_list, seed, draws, alpha, epsilons, step, run_doubling = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cands, pi, weight_means, weight_covs, sigma, menu, n2, phi = _stage1_posterior(
        cid, q, n, sigma_list, order, cands_list, seed
    )
    crn_seed = 7_000_000 + seed

    by_cs: dict[str, dict] = {}
    for cs in CSS:
        t_fix = time.perf_counter()
        r_fix = graph_mass_allocation(
            cands, pi, weight_means, weight_covs, sigma, menu, n2,
            phi=phi, starts=None, draws=draws, step=step,
            generator=torch.Generator().manual_seed(crn_seed),
            alpha=alpha, cs=cs,
        )
        sec_fix = time.perf_counter() - t_fix

        doubling = {}
        if run_doubling:
            for eps in epsilons:
                t_eps = time.perf_counter()
                r_eps = graph_mass_allocation(
                    cands, pi, weight_means, weight_covs, sigma, menu, n2,
                    phi=phi, starts=None, draws=draws, step=step,
                    generator=torch.Generator().manual_seed(crn_seed),
                    alpha=alpha, epsilon=eps, cs=cs,
                )
                sec_eps = time.perf_counter() - t_eps
                doubling[str(eps)] = {
                    "draws_used": int(r_eps["draws_used"]),
                    "certified": bool(r_eps["certified"]),
                    "regret_bound": float(r_eps["regret_bound"]),
                    "envelope_size": int(r_eps["envelope_size"]),
                    "value": float(r_eps["value"]),
                    "se": float(r_eps["se"]),
                    "evaluated": int(r_eps["evaluated"]),
                    "counts": [int(x) for x in r_eps["counts"].tolist()],
                    "seconds": round(sec_eps, 4),
                }

        by_cs[cs] = {
            "fixed": {
                "draws": draws,
                "regret_bound": float(r_fix["regret_bound"]),
                "envelope_size": int(r_fix["envelope_size"]),
                "value": float(r_fix["value"]),
                "se": float(r_fix["se"]),
                "evaluated": int(r_fix["evaluated"]),
                "counts": [int(x) for x in r_fix["counts"].tolist()],
                "seconds": round(sec_fix, 4),
            },
            "doubling": doubling,
        }

    return {
        "case": cid,
        "seed": seed,
        "crn_seed": crn_seed,
        "by_cs": by_cs,
        "seconds_total": round(time.perf_counter() - t0, 4),
    }


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def _cpu_model() -> str:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _summarize(rows: list[dict], epsilons: list[float]) -> tuple[dict, dict]:
    per_case: dict[str, dict] = {}
    b1_hits = 0
    b2_checks = {}
    for cid in CASE_IDS:
        crows = [r for r in rows if r["case"] == cid]
        if not crows:
            continue
        cs_summary: dict[str, dict] = {}
        for cs in CSS:
            g_vals = [r["by_cs"][cs]["fixed"]["regret_bound"] for r in crows]
            env_vals = [r["by_cs"][cs]["fixed"]["envelope_size"] for r in crows]
            dbl = {}
            for eps in epsilons:
                ek = str(eps)
                evals = [r["by_cs"][cs]["doubling"][ek] for r in crows if ek in r["by_cs"][cs]["doubling"]]
                if not evals:
                    continue
                certs = [e["certified"] for e in evals]
                ds = [e["draws_used"] for e in evals]
                gs = [e["regret_bound"] for e in evals]
                dbl[ek] = {
                    "k": len(evals),
                    "certified_count": sum(certs),
                    "certified_frac": sum(certs) / len(certs),
                    "median_draws_used": float(statistics.median(ds)),
                    "max_draws_used": int(max(ds)),
                    "median_regret_bound": float(statistics.median(gs)),
                    "max_regret_bound": float(max(gs)),
                    "seconds_total": round(sum(e["seconds"] for e in evals), 3),
                }
            cs_summary[cs] = {
                "k": len(crows),
                "envelope_size": int(env_vals[0]),
                "fixed_median_regret_bound": float(statistics.median(g_vals)),
                "fixed_max_regret_bound": float(max(g_vals)),
                "fixed_seconds_total": round(sum(r["by_cs"][cs]["fixed"]["seconds"] for r in crows), 3),
                "doubling": dbl,
            }
        ratio = cs_summary["betting"]["fixed_median_regret_bound"] / cs_summary["bernstein"]["fixed_median_regret_bound"]
        if ratio <= 0.7:
            b1_hits += 1
        if "0.05" in cs_summary["bernstein"]["doubling"] and "0.05" in cs_summary["betting"]["doubling"]:
            c_bern = cs_summary["bernstein"]["doubling"]["0.05"]["certified_count"]
            c_bett = cs_summary["betting"]["doubling"]["0.05"]["certified_count"]
            b2_checks[cid] = c_bett >= c_bern
        per_case[cid] = {
            "k": len(crows),
            "envelope_size": cs_summary["bernstein"]["envelope_size"],
            "betting_over_bernstein_fixed_median": ratio,
            "by_cs": cs_summary,
            "seconds_total": round(sum(r["seconds_total"] for r in crows), 3),
        }

    b1_verdict = "HIT" if b1_hits >= 3 else "MISS"
    b2_verdict = "HIT" if (len(b2_checks) > 0 and all(b2_checks.values())) else "MISS"
    preds = {
        "B1": {
            "description": "median D=400 regret_bound with betting <= 0.7 x bernstein in >= 3 of 4 cases",
            "cases_meeting_ratio": b1_hits,
            "verdict": b1_verdict,
        },
        "B2": {
            "description": "at eps=0.05, betting certifies at least as many seeds as bernstein in every tested case",
            "per_case": b2_checks,
            "verdict": b2_verdict,
        },
    }
    return per_case, preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--epsilons", type=float, nargs="*", default=[0.05, 0.02])
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run2-cases", type=str, nargs="*", default=list(DEFAULT_RUN2_CASES))
    ap.add_argument("--out", type=Path, default=ROOT / "results.json")
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    case_map = {c["id"]: c for c in p16_cases()}
    run2_set = set(args.run2_cases)
    jobs = []
    for cid in CASE_IDS:
        c = case_map[cid]
        q, n = int(c["q"]), int(c["budget_n"])
        sigma_list = [float(x) for x in c["sigma"].to(DT).tolist()]
        order = [int(x) for x in c["topological_order"]]
        cands_list = torch.stack([x["adj"].bool() for x in c["candidates"]], dim=0).tolist()
        for seed in range(DEFAULT_K[cid]):
            jobs.append((
                cid, q, n, sigma_list, order, cands_list, seed,
                args.draws, args.alpha, list(args.epsilons), args.step, cid in run2_set,
            ))

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_run_seed, jobs))
    else:
        rows = [_run_seed(j) for j in jobs]

    per_case, preds = _summarize(rows, list(args.epsilons))
    payload = {
        "issue": 2243,
        "git_sha": _git_sha(),
        "host": {
            "cpu": _cpu_model(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
        "protocol": {
            "cases": list(CASE_IDS),
            "k_per_case": DEFAULT_K,
            "run2_cases": list(args.run2_cases),
            "run2_not_run_cases": [c for c in CASE_IDS if c not in run2_set],
            "draws": args.draws,
            "cap": args.draws * 64,
            "alpha": args.alpha,
            "epsilons": list(args.epsilons),
            "step": args.step,
            "starts": "default",
            "cs_methods": list(CSS),
            "crn_seed_rule": "7_000_000 + seed",
            "workers": args.workers,
            "reused_2227_bernstein": False,
            "reason_rerun_bernstein": "stacked on PR #2246 (different library SHA than #2227)",
        },
        "wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "per_case": per_case,
        "predictions": preds,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"wall_seconds": payload["wall_seconds"], "per_case": per_case, "predictions": preds}, indent=2))


if __name__ == "__main__":
    main()
