"""P16 W95 / RQ2: MC expected-posterior-mass allocation on tanh P16-C5 (#2165).

Reuses stage-1 protocol, posterior, menu, and baseline policies from
`reports/p16-posterior-rate/run.py` (commit `691617a7`), and exact integrated
`log_pred` and vectorized samplers from `reports/p16-joint-bc/run.py` (#2160).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import graph_posterior

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_BASE = _load_mod("p16_posterior_rate_run", REPO / "reports" / "p16-posterior-rate" / "run.py")
_JBC = _load_mod("p16_joint_bc_run", REPO / "reports" / "p16-joint-bc" / "run.py")

_node_posteriors = _JBC._node_posteriors
_sample_batch = _JBC._sample_batch
_sample_weights_batch = _JBC._sample_weights_batch
log_pred = _JBC.log_pred
_topo_order = _JBC._topo_order

ROOT, DT = Path(__file__).resolve().parent, torch.float64


def _prepare_crn(
    pi: torch.Tensor, node_posts: list, n2: int, q: int, D: int, crn_seed: int
) -> dict:
    """Pre-draw CRN (graph labels, per-graph weight draws, noise Z) for U_hat."""
    K = int(pi.shape[0])
    gen = torch.Generator().manual_seed(crn_seed)
    a_d = torch.multinomial(pi, D, replacement=True, generator=gen)
    graph_weights = []
    for a in range(K):
        mask = a_d == a
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        e_a = sum(int(pa.numel()) for pa, _, _, _ in node_posts[a])
        z_w = torch.randn((cnt, e_a), generator=gen, dtype=DT)
        W_a = _sample_weights_batch(node_posts[a], q, z_w)
        graph_weights.append((a, mask, W_a))
    Z = torch.randn((D, n2, q), generator=gen, dtype=DT)
    return {"a_d": a_d, "graph_weights": graph_weights, "Z": Z, "D": D}


def _eval_u_hat(
    alloc: tuple[int, ...],
    crn: dict,
    pi: torch.Tensor,
    node_posts: list,
    orders: list[list[int]],
    sigma: torch.Tensor,
    menu: list[tuple[int, ...]],
    phi: str,
) -> tuple[float, float, torch.Tensor]:
    """Evaluate U_hat(alloc, crn): mean, SE, and per-dataset posterior mass."""
    D = crn["D"]
    Z = crn["Z"]
    a_d = crn["a_d"]
    K = int(pi.shape[0])
    targets = _BASE._expand_targets(menu, list(alloc))
    X = torch.empty_like(Z)
    for a, mask, W_a in crn["graph_weights"]:
        X[mask] = _sample_batch(W_a, sigma, orders[a], targets, Z[mask], phi)
    log_pi = torch.log(pi.clamp_min(1e-300))
    logits = torch.full((D, K), -float("inf"), dtype=DT)
    for b in range(K):
        if float(pi[b].item()) > 0.0:
            logits[:, b] = log_pi[b] + log_pred(node_posts[b], X, targets, sigma, phi)
    probs = torch.softmax(logits, dim=1)
    mass = probs[torch.arange(D), a_d]
    mean = float(mass.mean().item())
    se = float(mass.std(unbiased=True).item()) / math.sqrt(D)
    return mean, se, mass


def _run_seed(args: tuple) -> dict:
    cid, q, n, sigma_list, order, cands_list, seed, D, step, max_greedy, no_greedy = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    sigma = torch.tensor(sigma_list, dtype=DT)
    cands = torch.tensor(cands_list, dtype=torch.bool)
    true_adj, K = cands[0], int(cands.shape[0])
    menu, M = [()] + [(j,) for j in range(q)], q + 1
    phi = "tanh" if cid == "P16-C5" else "identity"
    prior = torch.full((K,), 1.0 / K, dtype=DT)
    bal_w = torch.full((M,), 1.0 / M, dtype=DT)
    n1, n2 = n // 2, n - (n // 2)

    obs_T = [()] * n
    rnd_T = _BASE._expand_targets(menu, _BASE._largest_remainder(bal_w, n))
    W_true = torch.zeros((q, q), dtype=DT)
    W_true[true_adj] = torch.randn(
        int(true_adj.sum().item()), generator=torch.Generator().manual_seed(seed), dtype=DT
    )
    Z = torch.randn((n, q), generator=torch.Generator().manual_seed(10_000 + seed), dtype=DT)

    w_ora, _, _, _ = _BASE._rate_weights(W_true, 0, cands, sigma, menu, phi)
    ora_T = _BASE._expand_targets(menu, _BASE._largest_remainder(w_ora, n))

    T1 = [()] * n1
    X1 = _BASE._sample_from_noise(W_true, sigma, order, T1, Z[:n1], phi)
    pi = graph_posterior(X1, T1, cands, sigma, tau=1.0, phi=phi, prior=prior)["posterior"]
    map_idx = int(torch.argmax(pi).item())
    W_hat = _BASE._posterior_mean_weights(X1, T1, cands[map_idx], sigma, tau=1.0, phi=phi)
    w_ts, _, _, _ = _BASE._rate_weights(W_hat, map_idx, cands, sigma, menu, phi)
    w_pr, _, _ = _BASE._posterior_rate_weights(X1, T1, cands, sigma, menu, phi, prior)

    c_bal = tuple(_BASE._largest_remainder(bal_w, n2))
    c_ts = tuple(_BASE._largest_remainder(w_ts, n2))
    c_pr = tuple(_BASE._largest_remainder(w_pr, n2))

    orders = [_topo_order(cands[a]) for a in range(K)]
    node_posts = _node_posteriors(X1, T1, cands, sigma, tau=1.0, phi=phi)
    crn = _prepare_crn(pi, node_posts, n2, q, D, 7_000_000 + seed)

    cache: dict[tuple[int, ...], tuple[float, float, torch.Tensor]] = {}

    def get_u(cnts: tuple[int, ...]) -> tuple[float, float, torch.Tensor]:
        if cnts not in cache:
            cache[cnts] = _eval_u_hat(cnts, crn, pi, node_posts, orders, sigma, menu, phi)
        return cache[cnts]

    # 1. mc_mass_two_stage: best of 3 baselines + all 5-unit moves from that best
    u_bal, _, _ = get_u(c_bal)
    best3, best3_u = c_bal, u_bal
    for c in (c_bal, c_ts, c_pr):
        uc, _, _ = get_u(c)
        if uc > best3_u:
            best3_u, best3 = uc, c

    ts_mc_c, ts_mc_u = best3, best3_u
    for i in range(M):
        if best3[i] < step:
            continue
        for j in range(M):
            if i == j:
                continue
            cand = list(best3)
            cand[i] -= step
            cand[j] += step
            ct = tuple(cand)
            uc, _, _ = get_u(ct)
            if uc > ts_mc_u or (uc == ts_mc_u and ct == c_bal):
                ts_mc_u, ts_mc_c = uc, ct
    if ts_mc_u == u_bal:
        ts_mc_c = c_bal

    # 2. mc_mass_greedy: start at balanced, <= max_greedy 5-unit moves with gain > 2 paired SE
    greedy_steps = 0
    gr_mc_c = None
    if not no_greedy:
        cur_c = c_bal
        _, _, cur_mass = get_u(cur_c)
        for _ in range(max_greedy):
            best_move = None
            best_gain = 0.0
            best_se = float("inf")
            best_mass = None
            for i in range(M):
                if cur_c[i] < step:
                    continue
                for j in range(M):
                    if i == j:
                        continue
                    cand = list(cur_c)
                    cand[i] -= step
                    cand[j] += step
                    ct = tuple(cand)
                    _, _, cm = get_u(ct)
                    diff = cm - cur_mass
                    gain = float(diff.mean().item())
                    se = float(diff.std(unbiased=True).item()) / math.sqrt(D)
                    if gain > best_gain:
                        best_gain, best_se, best_move, best_mass = gain, se, ct, cm
            if best_move is not None and best_gain > 2.0 * best_se:
                cur_c = best_move
                cur_mass = best_mass
                greedy_steps += 1
            else:
                break
        gr_mc_c = cur_c

    # 3. Winner's-curse check on fresh CRN (seed 8_000_000 + seed, D)
    crn_fresh = _prepare_crn(pi, node_posts, n2, q, D, 8_000_000 + seed)
    _, _, f_bal = _eval_u_hat(c_bal, crn_fresh, pi, node_posts, orders, sigma, menu, phi)
    _, _, f_ts = _eval_u_hat(ts_mc_c, crn_fresh, pi, node_posts, orders, sigma, menu, phi)
    wc_ts = float((f_ts - f_bal).mean().item())
    wc_gr = None
    if gr_mc_c is not None:
        _, _, f_gr = _eval_u_hat(gr_mc_c, crn_fresh, pi, node_posts, orders, sigma, menu, phi)
        wc_gr = float((f_gr - f_bal).mean().item())

    ts_T = T1 + _BASE._expand_targets(menu, list(c_ts))
    pr_T = T1 + _BASE._expand_targets(menu, list(c_pr))
    mc_ts_T = T1 + _BASE._expand_targets(menu, list(ts_mc_c))

    eval_pairs = [
        ("observational", obs_T),
        ("random", rnd_T),
        ("rate_oracle", ora_T),
        ("rate_two_stage", ts_T),
        ("posterior_rate_two_stage", pr_T),
        ("mc_mass_two_stage", mc_ts_T),
    ]
    if gr_mc_c is not None:
        eval_pairs.append(("mc_mass_greedy", T1 + _BASE._expand_targets(menu, list(gr_mc_c))))

    metrics = {}
    for p, T in eval_pairs:
        X = _BASE._sample_from_noise(W_true, sigma, order, T, Z, phi)
        res = graph_posterior(X, T, cands, sigma, tau=1.0, phi=phi, prior=prior)
        post, lm = res["posterior"], res["log_marginal"]
        metrics[p] = {
            "mass": float(post[0].item()),
            "map": 1.0 if int(torch.argmax(post).item()) == 0 else 0.0,
            "lbf": float(lm[0].item() - lm[1:].max().item()),
        }
    return {
        "seed": seed,
        "metrics": metrics,
        "wc_ts": wc_ts,
        "wc_gr": wc_gr,
        "greedy_steps": greedy_steps,
        "n_evals": len(cache),
        "cpu_s": time.perf_counter() - t0,
    }


def _check() -> bool:
    """2-node, K=2, identity phi, 1 obs unit: verify U_hat(D=200000) vs 2-D quadrature."""
    from scipy import integrate

    sigma = torch.tensor([0.8, 0.6], dtype=DT)
    pi = torch.tensor([0.6, 0.4], dtype=DT)
    # Graph 0: X0 -> X1 (mu=0.7, s=0.4); Graph 1: X1 -> X0 (mu=-0.5, s=0.35)
    empty_pa = torch.empty(0, dtype=torch.long)
    empty_v = torch.empty(0, dtype=DT)
    empty_m = torch.empty((0, 0), dtype=DT)
    node_posts = [
        [
            (empty_pa, empty_v, empty_m, empty_m),
            (torch.tensor([0], dtype=torch.long), torch.tensor([0.7], dtype=DT),
             torch.tensor([[0.16]], dtype=DT), torch.tensor([[0.4]], dtype=DT)),
        ],
        [
            (torch.tensor([1], dtype=torch.long), torch.tensor([-0.5], dtype=DT),
             torch.tensor([[0.1225]], dtype=DT), torch.tensor([[0.35]], dtype=DT)),
            (empty_pa, empty_v, empty_m, empty_m),
        ],
    ]
    orders = [[0, 1], [1, 0]]
    menu = [()]

    def integrand(x1: float, x0: float) -> float:
        X = torch.tensor([[x0, x1]], dtype=DT)
        p0 = math.exp(float(log_pred(node_posts[0], X, [()], sigma, "identity").item()))
        p1 = math.exp(float(log_pred(node_posts[1], X, [()], sigma, "identity").item()))
        w0, w1 = 0.6 * p0, 0.4 * p1
        denom = w0 + w1
        if denom == 0.0:
            return 0.0
        return (w0 * w0 + w1 * w1) / denom

    u_exact, _ = integrate.dblquad(
        integrand, -8.0, 8.0, lambda _: -8.0, lambda _: 8.0, epsabs=1e-7, epsrel=1e-6
    )

    crn = _prepare_crn(pi, node_posts, n2=1, q=2, D=200_000, crn_seed=9_000_001)
    u_hat, se, _ = _eval_u_hat((1,), crn, pi, node_posts, orders, sigma, menu, "identity")
    err = abs(u_hat - u_exact)
    ok = err <= 4.0 * se
    print(
        f"CHECK U_hat vs 2D quadrature: U_hat={u_hat:.6f} SE={se:.6f} "
        f"U_exact={u_exact:.6f} |err|={err:.6f} ({err / se:.2f} SE) -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def _run_pool(fn, tasks: list, workers: int) -> list:
    if workers <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, tasks))


def _mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1))
    return m, sd / math.sqrt(n)


def _run_case(case: dict, args, sha: str, host: dict) -> dict:
    t_start = time.perf_counter()
    cid = case["id"]
    base_args = (
        cid, int(case["q"]), int(case["budget_n"]), case["sigma"].to(DT).tolist(),
        list(case["topological_order"]),
        torch.stack([c["adj"].bool() for c in case["candidates"]], dim=0).tolist(),
    )

    # Worker-invariance check on seeds 0-1 (1 vs 2 workers)
    inv_tasks = [base_args + (s, args.d, args.step, args.max_greedy, args.no_greedy) for s in (0, 1)]
    r1 = _run_pool(_run_seed, inv_tasks, 1)
    r2 = _run_pool(_run_seed, inv_tasks, 2)
    for a, b in zip(r1, r2):
        assert a["metrics"] == b["metrics"], f"worker invariance failed on {cid} seed {a['seed']}"
        assert a["wc_ts"] == b["wc_ts"] and a["wc_gr"] == b["wc_gr"]
    print(f"{cid}: Worker invariance (seeds 0-1, 1 vs 2 workers): PASS", flush=True)

    tasks = [base_args + (s, args.d, args.step, args.max_greedy, args.no_greedy) for s in range(100)]
    rows = _run_pool(_run_seed, tasks, args.workers)
    wall_s = time.perf_counter() - t_start
    cpu_s = sum(r["cpu_s"] for r in rows)

    policies = (
        "observational", "random", "rate_oracle",
        "rate_two_stage", "posterior_rate_two_stage",
        "mc_mass_two_stage", "mc_mass_greedy",
    )
    active_policies = policies[:-1] if args.no_greedy else policies
    table = {}
    for p in active_policies:
        ms = [r["metrics"][p]["mass"] for r in rows]
        maps = [r["metrics"][p]["map"] for r in rows]
        lbfs = [r["metrics"][p]["lbf"] for r in rows]
        m_mean, m_se = _mean_se(ms)
        l_mean, l_se = _mean_se(lbfs)
        rnd_ms = [r["metrics"]["random"]["mass"] for r in rows]
        ts_ms = [r["metrics"]["rate_two_stage"]["mass"] for r in rows]
        d_rnd, se_rnd = _mean_se([x - y for x, y in zip(ms, rnd_ms)])
        z_rnd = _BASE._paired_z(ms, rnd_ms)
        d_ts, se_ts = _mean_se([x - y for x, y in zip(ms, ts_ms)])
        z_ts = _BASE._paired_z(ms, ts_ms)
        table[p] = {
            "mass_mean": m_mean, "mass_se": m_se,
            "map_rate": sum(maps) / len(maps),
            "lbf_mean": l_mean, "lbf_se": l_se,
            "vs_random": {"diff": d_rnd, "se": se_rnd, "z": z_rnd},
            "vs_rate_two_stage": {"diff": d_ts, "se": se_ts, "z": z_ts},
        }
    if args.no_greedy:
        table["mc_mass_greedy"] = "NOT_RUN (cost; #2180 ruling)"

    wc_ts_m, wc_ts_se = _mean_se([r["wc_ts"] for r in rows])
    winners_curse = {"mc_mass_two_stage": {"mean": wc_ts_m, "se": wc_ts_se}}
    if args.no_greedy:
        winners_curse["mc_mass_greedy"] = "NOT_RUN (cost; #2180 ruling)"
        p1 = table["mc_mass_two_stage"]["vs_rate_two_stage"]["z"] >= 2.0
        p2 = table["mc_mass_two_stage"]["vs_random"]["z"] > -2.0
        p3 = wc_ts_m > 0.0
    else:
        wc_gr_m, wc_gr_se = _mean_se([r["wc_gr"] for r in rows])
        winners_curse["mc_mass_greedy"] = {"mean": wc_gr_m, "se": wc_gr_se}
        p1 = (table["mc_mass_two_stage"]["vs_rate_two_stage"]["z"] >= 2.0) or (
            table["mc_mass_greedy"]["vs_rate_two_stage"]["z"] >= 2.0
        )
        p2 = (table["mc_mass_two_stage"]["vs_random"]["z"] > -2.0) and (
            table["mc_mass_greedy"]["vs_random"]["z"] > -2.0
        )
        p3 = (wc_ts_m > 0.0) and (wc_gr_m > 0.0)

    out = {
        "library_sha": sha,
        "host": host,
        "config": {"D": args.d, "step": args.step, "max_greedy": args.max_greedy, "workers": args.workers},
        "wall_s": wall_s, "cpu_s": cpu_s,
        "table": table,
        "winners_curse": winners_curse,
        "mean_greedy_steps": sum(r["greedy_steps"] for r in rows) / len(rows),
        "mean_evals": sum(r["n_evals"] for r in rows) / len(rows),
        "predictions": {
            "P1_W26_G2": "HIT" if p1 else "MISS",
            "P2_no_loss_vs_random": "HIT" if p2 else "MISS",
            "P3_fresh_crn_gain_pos": "HIT" if p3 else "MISS",
        },
    }
    if cid != "P16-C5":
        out["predictions"] = {
            "P4_no_loss_vs_random": "HIT" if table["mc_mass_two_stage"]["vs_random"]["z"] > -2.0 else "MISS",
            "P5_nonneg_vs_rate_two_stage": "HIT" if table["mc_mass_two_stage"]["vs_rate_two_stage"]["z"] >= 0.0 else "MISS",
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cases", type=str, default="P16-C5")
    ap.add_argument("--no-greedy", action="store_true")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--d", type=int, default=400)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--max-greedy", type=int, default=10)
    args = ap.parse_args()

    if args.check:
        sys.exit(0 if _check() else 1)

    assert _check(), "2D quadrature check failed"
    case_map = {c["id"]: c for c in p16_cases()}
    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    host = {
        "cpu": platform.processor(), "os": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__,
    }

    if case_ids == ["P16-C5"] and not args.no_greedy and not args.out:
        out = _run_case(case_map["P16-C5"], args, sha, host)
        (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        table, wc_ts_m, wc_ts_se = out["table"], out["winners_curse"]["mc_mass_two_stage"]["mean"], out["winners_curse"]["mc_mass_two_stage"]["se"]
        wc_gr_m, wc_gr_se = out["winners_curse"]["mc_mass_greedy"]["mean"], out["winners_curse"]["mc_mass_greedy"]["se"]
        wall_s, cpu_s = out["wall_s"], out["cpu_s"]
        policies = tuple(table.keys())
        lines = [
            "# P16 W95 / RQ2: MC expected-posterior-mass allocation on tanh P16-C5 (#2165)",
            "",
            f"- **Library SHA:** `{sha}`",
            f"- **Host:** {host['cpu']}, {host['os']}, Python {host['python']}, torch {host['torch']}",
            f"- **Config:** D = {args.d}, step = {args.step}, max_greedy = {args.max_greedy}, workers = {args.workers}",
            f"- **Runtime:** wall {wall_s:.2f} s, CPU {cpu_s:.2f} s (mean evals/seed {out['mean_evals']:.1f}, mean greedy steps {out['mean_greedy_steps']:.2f})",
            "",
            "## P16-C5 (tanh, n = 100, 100 seeds)",
            "",
            "| Policy | True-graph mass | MAP = true | log BF | vs `random` (Δ ± SE, z) | vs `rate_two_stage` (Δ ± SE, z) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for p in policies:
            t = table[p]
            vr, vt = t["vs_random"], t["vs_rate_two_stage"]
            lines.append(
                f"| `{p}` | {t['mass_mean']:.4f} ± {t['mass_se']:.4f} | {t['map_rate']:.2f} | "
                f"{t['lbf_mean']:.3f} ± {t['lbf_se']:.3f} | "
                f"{vr['diff']:+.4f} ± {vr['se']:.4f} ({vr['z']:+.2f}) | "
                f"{vt['diff']:+.4f} ± {vt['se']:.4f} ({vt['z']:+.2f}) |"
            )
        lines += [
            "",
            "## Winner's-curse check (fresh CRN, seed `8_000_000 + seed`, D = 400)",
            "",
            f"- `mc_mass_two_stage` − `balanced`: **{wc_ts_m:+.5f} ± {wc_ts_se:.5f}**",
            f"- `mc_mass_greedy` − `balanced`: **{wc_gr_m:+.5f} ± {wc_gr_se:.5f}**",
            "",
            "## Predictions",
            "",
            f"- **P1 (W26 G2, z ≥ +2 vs `rate_two_stage`):** **{out['predictions']['P1_W26_G2']}**",
            f"- **P2 (no loss vs `random`, z > −2 for both):** **{out['predictions']['P2_no_loss_vs_random']}**",
            f"- **P3 (fresh-CRN gain > 0 in mean):** **{out['predictions']['P3_fresh_crn_gain_pos']}**",
            "",
        ]
        (ROOT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"Done in {wall_s:.2f}s wall ({cpu_s:.2f}s CPU). Predictions: {out['predictions']}")
        return

    results = {}
    for cid in case_ids:
        res = _run_case(case_map[cid], args, sha, host)
        results[cid] = res
        print(f"{cid}: done in {res['wall_s']:.2f}s wall ({res['cpu_s']:.2f}s CPU). Predictions: {res['predictions']}", flush=True)
    out_path = Path(args.out) if args.out else (ROOT / "results_c1c3.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
