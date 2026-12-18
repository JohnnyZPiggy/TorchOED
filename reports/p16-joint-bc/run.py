"""P16 W95 / RQ2: §309 finite-n joint Bhattacharyya bound falsification and C5 pilot (#2154).

Reuses case definitions, stage-1 protocol, posterior computation, SCM sampler, menu,
and baseline policies from `reports/p16-posterior-rate/run.py` (commit `691617a7`).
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

_BASE_SPEC = importlib.util.spec_from_file_location(
    "p16_posterior_rate_run", REPO / "reports" / "p16-posterior-rate" / "run.py"
)
_BASE = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE)

ROOT, DT = Path(__file__).resolve().parent, torch.float64
_LOG2PI = math.log(2.0 * math.pi)
_LOG2 = math.log(2.0)

def _node_posteriors(X1: torch.Tensor, T1: list[tuple[int, ...]], cands: torch.Tensor, sigma: torch.Tensor, tau: float, phi: str,) -> list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Per-graph, per-node (pa_idx, mu, Sigma, chol_Sigma) from stage-1 data."""
    K, q = int(cands.shape[0]), int(cands.shape[1])
    out = []
    for a in range(K):
        W_mean, cov = _BASE._posterior_weight_dist(X1, T1, cands[a], sigma, tau=tau, phi=phi)
        nodes = []
        off = 0
        for j in range(q):
            pa = torch.nonzero(cands[a, j], as_tuple=False).flatten()
            k = int(pa.numel())
            if k == 0:
                nodes.append((pa, torch.empty(0, dtype=DT), torch.empty((0, 0), dtype=DT), torch.empty((0, 0), dtype=DT)))
            else:
                mu = W_mean[j, pa]
                S = cov[off:off + k, off:off + k]
                L = torch.linalg.cholesky(S)
                nodes.append((pa, mu, S, L))
                off += k
        out.append(nodes)
    return out

def _sample_batch(W_batch: torch.Tensor, sigma: torch.Tensor, order: list[int], targets: list[tuple[int, ...]], Z: torch.Tensor, phi: str,) -> torch.Tensor:
    """Vectorized SCM sampler matching `_BASE._sample_from_noise` for (D, n, q)."""
    D, n, q = Z.shape
    X = torch.zeros((D, n, q), dtype=DT)
    is_tanh = phi == "tanh"
    targeted = torch.zeros((n, q), dtype=torch.bool)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    for j in order:
        t_j = targeted[:, j]
        if t_j.any():
            X[:, t_j, j] = Z[:, t_j, j]
        if (~t_j).any():
            obs = ~t_j
            z_prev = torch.tanh(X[:, obs, :]) if is_tanh else X[:, obs, :]
            X[:, obs, j] = torch.einsum("dmq,dq->dm", z_prev, W_batch[:, j, :]) + sigma[j] * Z[:, obs, j]
    return X

def _sample_weights_batch(nodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], q: int, z_w: torch.Tensor,) -> torch.Tensor:
    """Sample (D, q, q) weight matrices from independent per-node Gaussian posteriors."""
    D = int(z_w.shape[0])
    W = torch.zeros((D, q, q), dtype=DT)
    off = 0
    for j, (pa, mu, _, L) in enumerate(nodes):
        k = int(pa.numel())
        if k > 0:
            W[:, j, pa] = mu.unsqueeze(0) + z_w[:, off:off + k] @ L.T
            off += k
    return W

def log_pred(nodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], X: torch.Tensor, targets: list[tuple[int, ...]], sigma: torch.Tensor, phi: str,) -> torch.Tensor:
    """§309 (b) exact integrated stage-2 log predictive density (omitting common intervention terms)."""
    squeezed = X.ndim == 2
    Xb = X.unsqueeze(0) if squeezed else X
    D, n, q = Xb.shape
    Z = torch.tanh(Xb) if phi == "tanh" else Xb
    targeted = torch.zeros((n, q), dtype=torch.bool)
    for r, T in enumerate(targets):
        if T:
            targeted[r, list(T)] = True
    total = torch.zeros(D, dtype=DT)
    for j, (pa, mu, S, _) in enumerate(nodes):
        R = torch.nonzero(~targeted[:, j], as_tuple=False).flatten()
        m = int(R.numel())
        if m == 0:
            continue
        s2 = float(sigma[j].item() ** 2)
        y = Xb[:, R, j]
        k = int(pa.numel())
        if k == 0:
            total = total - 0.5 * (m * (_LOG2PI + math.log(s2)) + (y * y).sum(dim=1) / s2)
        else:
            H = Z[:, R, :][:, :, pa]
            resid = y - torch.einsum("dmk,k->dm", H, mu)
            HS = torch.einsum("dmk,kl->dml", H, S)
            V = torch.einsum("dmk,dnk->dmn", HS, H)
            V.diagonal(dim1=-2, dim2=-1).add_(s2)
            L = torch.linalg.cholesky(V)
            sol = torch.linalg.solve_triangular(L, resid.unsqueeze(-1), upper=False).squeeze(-1)
            logdet = 2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(dim=1)
            total = total - 0.5 * (m * _LOG2PI + logdet + (sol * sol).sum(dim=1))
    return total[0] if squeezed else total

def _topo_order(adj: torch.Tensor) -> list[int]:
    """Topological order for a DAG adjacency matrix (adj[j, l] = 1 means l -> j)."""
    q = int(adj.shape[0])
    indeg = adj.sum(dim=1).to(torch.long).tolist()
    order: list[int] = []
    ready = [j for j in range(q) if indeg[j] == 0]
    while ready:
        j = ready.pop(0)
        order.append(j)
        for nxt in range(q):
            if bool(adj[nxt, j].item()):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
    assert len(order) == q, "candidate graph is not a DAG"
    return order

def _prepare_crn_pairs(pi: torch.Tensor, node_posts: list, n2: int, q: int, D: int, seed: int, cutoff: float,) -> tuple[list[tuple[int, int, float, torch.Tensor, torch.Tensor, torch.Tensor]], float]:
    """Pre-draw common random numbers (choose_b, W_mix, Z) for all kept pairs."""
    K = int(pi.shape[0])
    pairs = []
    max_w = 0.0
    for a in range(K):
        for b in range(a + 1, K):
            w = math.sqrt(float(pi[a].item() * pi[b].item()))
            if w > max_w:
                max_w = w
            pairs.append((a, b, w))
    thresh = cutoff * max_w
    kept, dropped = [], 0.0
    for a, b, w in pairs:
        if w < thresh or w == 0.0:
            dropped += w
            continue
        gen = torch.Generator().manual_seed(1_000_000 + seed * 10_000 + a * 100 + b)
        choose_b = torch.rand(D, generator=gen, dtype=DT) < 0.5
        e_a = sum(int(pa.numel()) for pa, _, _, _ in node_posts[a])
        e_b = sum(int(pa.numel()) for pa, _, _, _ in node_posts[b])
        W_a = _sample_weights_batch(node_posts[a], q, torch.randn((D, e_a), generator=gen, dtype=DT))
        W_b = _sample_weights_batch(node_posts[b], q, torch.randn((D, e_b), generator=gen, dtype=DT))
        W_mix = torch.where(choose_b.view(D, 1, 1), W_b, W_a)
        Z = torch.randn((D, n2, q), generator=gen, dtype=DT)
        kept.append((a, b, w, choose_b, W_mix, Z))
    return kept, dropped

def estimate_j_hat(kept_pairs: list, dropped: float, node_posts: list, orders: list[list[int]], sigma: torch.Tensor, targets: list[tuple[int, ...]], phi: str,) -> tuple[float, float]:
    """§309 (c) unbiased bounded estimator Ĵ and its standard error."""
    j_sum = dropped
    var_sum = 0.0
    for a, b, w, choose_b, W_mix, Z in kept_pairs:
        X = torch.empty_like(Z)
        ma, mb = ~choose_b, choose_b
        if ma.any():
            X[ma] = _sample_batch(W_mix[ma], sigma, orders[a], targets, Z[ma], phi)
        if mb.any():
            X[mb] = _sample_batch(W_mix[mb], sigma, orders[b], targets, Z[mb], phi)
        la = log_pred(node_posts[a], X, targets, sigma, phi)
        lb = log_pred(node_posts[b], X, targets, sigma, phi)
        z_val = torch.exp(0.5 * (la + lb) - torch.logaddexp(la, lb) + _LOG2)
        j_sum += w * float(z_val.mean().item())
        var_sum += (w * w) * float(z_val.var(unbiased=True).item()) / int(z_val.numel())
    return j_sum, math.sqrt(var_sum)

def _mc_bayes_error(pi: torch.Tensor, node_posts: list, orders: list[list[int]], sigma: torch.Tensor, targets: list[tuple[int, ...]], phi: str, n_mc: int, seed: int,) -> tuple[float, float]:
    """Monte-Carlo stage-2 Bayes error under the posterior predictive mixture."""
    K, q, n2 = int(pi.shape[0]), int(sigma.shape[0]), len(targets)
    gen = torch.Generator().manual_seed(5_000_000 + seed)
    g_idx = torch.multinomial(pi, n_mc, replacement=True, generator=gen)
    Z = torch.randn((n_mc, n2, q), generator=gen, dtype=DT)
    X = torch.empty((n_mc, n2, q), dtype=DT)
    for a in range(K):
        mask = g_idx == a
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        e_a = sum(int(pa.numel()) for pa, _, _, _ in node_posts[a])
        W_a = _sample_weights_batch(node_posts[a], q, torch.randn((cnt, e_a), generator=gen, dtype=DT))
        X[mask] = _sample_batch(W_a, sigma, orders[a], targets, Z[mask], phi)
    log_pi = torch.log(pi.clamp_min(1e-300))
    scores = torch.full((n_mc, K), -float("inf"), dtype=DT)
    for a in range(K):
        if float(pi[a].item()) > 0.0:
            scores[:, a] = log_pred(node_posts[a], X, targets, sigma, phi) + log_pi[a]
    err = float((torch.argmax(scores, dim=1) != g_idx).to(DT).mean().item())
    return err, math.sqrt(err * (1.0 - err) / n_mc)

def _run_part_a_seed(args: tuple) -> dict:
    cid, q, n, sigma_list, order, cands_list, seed, d_a, n_mc, cutoff = args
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

    W_true = torch.zeros((q, q), dtype=DT)
    W_true[true_adj] = torch.randn(int(true_adj.sum().item()), generator=torch.Generator().manual_seed(seed), dtype=DT)
    Z = torch.randn((n, q), generator=torch.Generator().manual_seed(10_000 + seed), dtype=DT)
    T1 = [()] * n1
    X1 = _BASE._sample_from_noise(W_true, sigma, order, T1, Z[:n1], phi)

    pi = graph_posterior(X1, T1, cands, sigma, tau=1.0, phi=phi, prior=prior)["posterior"]
    map_idx = int(torch.argmax(pi).item())
    W_hat = _BASE._posterior_mean_weights(X1, T1, cands[map_idx], sigma, tau=1.0, phi=phi)
    w_ts, _, _, _ = _BASE._rate_weights(W_hat, map_idx, cands, sigma, menu, phi)
    w_pr, _, _ = _BASE._posterior_rate_weights(X1, T1, cands, sigma, menu, phi, prior)
    orders = [_topo_order(cands[a]) for a in range(K)]
    node_posts = _node_posteriors(X1, T1, cands, sigma, tau=1.0, phi=phi)
    kept, dropped = _prepare_crn_pairs(pi, node_posts, n2, q, d_a, seed, cutoff)

    allocs = {
        "random": _BASE._largest_remainder(bal_w, n2),
        "rate_two_stage": _BASE._largest_remainder(w_ts, n2),
        "posterior_rate_two_stage": _BASE._largest_remainder(w_pr, n2),
    }
    evals = {}
    for name, counts in allocs.items():
        T2 = _BASE._expand_targets(menu, counts)
        j_hat, se_j = estimate_j_hat(kept, dropped, node_posts, orders, sigma, T2, phi)
        mc_err, se_err = _mc_bayes_error(pi, node_posts, orders, sigma, T2, phi, n_mc, seed * 10 + len(evals))
        margin = (j_hat + 4.0 * se_j) - (mc_err - 4.0 * se_err)
        se_comb = math.sqrt(se_j * se_j + se_err * se_err)
        evals[name] = {
            "j_hat": j_hat,
            "se_j": se_j,
            "mc_err": mc_err,
            "se_err": se_err,
            "margin": margin,
            "margin_se": (j_hat - mc_err) / se_comb if se_comb > 0.0 else float("inf"),
            "pass_4se": margin >= 0.0,
        }
    return {"case": cid, "seed": seed, "evals": evals, "cpu_s": time.perf_counter() - t0}

def _run_part_b_seed(args: tuple) -> dict:
    cid, q, n, sigma_list, order, cands_list, seed, d_b, step, cutoff = args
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
    W_true[true_adj] = torch.randn(int(true_adj.sum().item()), generator=torch.Generator().manual_seed(seed), dtype=DT)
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
    kept, dropped = _prepare_crn_pairs(pi, node_posts, n2, q, d_b, seed, cutoff)

    cache: dict[tuple[int, ...], float] = {}

    def eval_alloc(cnts: tuple[int, ...]) -> float:
        if cnts not in cache:
            T2 = _BASE._expand_targets(menu, list(cnts))
            cache[cnts], _ = estimate_j_hat(kept, dropped, node_posts, orders, sigma, T2, phi)
        return cache[cnts]

    j_bal = eval_alloc(c_bal)
    base_list = [c_bal, c_ts, c_pr]
    best3 = c_bal
    best3_j = j_bal
    for c in base_list:
        jc = eval_alloc(c)
        if jc < best3_j:
            best3_j, best3 = jc, c

    best_c, best_j = best3, best3_j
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
            jc = eval_alloc(ct)
            if jc < best_j or (jc == best_j and ct == c_bal):
                best_j, best_c = jc, ct
    if best_j == j_bal:
        best_c = c_bal

    ts_T = T1 + _BASE._expand_targets(menu, list(c_ts))
    pr_T = T1 + _BASE._expand_targets(menu, list(c_pr))
    jb_T = T1 + _BASE._expand_targets(menu, list(best_c))

    metrics = {}
    for p, T in (
        ("observational", obs_T),
        ("random", rnd_T),
        ("rate_oracle", ora_T),
        ("rate_two_stage", ts_T),
        ("posterior_rate_two_stage", pr_T),
        ("joint_bc_two_stage", jb_T),
    ):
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
        "j_bal": j_bal,
        "j_chosen": best_j,
        "rel_red": (j_bal - best_j) / j_bal if j_bal > 0.0 else 0.0,
        "n_evals": len(cache),
        "cpu_s": time.perf_counter() - t0,
    }

def _check() -> bool:
    """Verify §309 (b) log_pred against 1-D scipy quadrature on a 2-node tanh chain (n=3)."""
    from scipy import integrate

    sigma = torch.tensor([0.7, 0.5], dtype=DT)
    mu0, s0 = 0.6, 0.4
    pa1 = torch.tensor([0], dtype=torch.long)
    nodes = [
        (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=DT), torch.empty((0, 0), dtype=DT), torch.empty((0, 0), dtype=DT)),
        (pa1, torch.tensor([mu0], dtype=DT), torch.tensor([[s0 * s0]], dtype=DT), torch.tensor([[s0]], dtype=DT)),
    ]
    X = torch.tensor([[0.8, 0.3], [-1.1, -0.5], [0.4, 0.9]], dtype=DT)
    targets = [(), (0,), ()]
    lp = float(log_pred(nodes, X, targets, sigma, "tanh").item())

    x0_obs = [0.8, 0.4]
    log_p0 = sum(-0.5 * (_LOG2PI + math.log(0.49) + x * x / 0.49) for x in x0_obs)
    t_vals = [math.tanh(float(X[r, 0].item())) for r in range(3)]
    y1_vals = [float(X[r, 1].item()) for r in range(3)]

    def integrand(w: float) -> float:
        lp_w = -0.5 * (_LOG2PI + math.log(s0 * s0) + ((w - mu0) / s0) ** 2)
        lp_y = sum(-0.5 * (_LOG2PI + math.log(0.25) + ((y - w * t) ** 2) / 0.25) for y, t in zip(y1_vals, t_vals))
        return math.exp(lp_w + lp_y)

    val, _ = integrate.quad(integrand, mu0 - 12 * s0, mu0 + 12 * s0, epsabs=1e-14, epsrel=1e-13)
    ref = log_p0 + math.log(val)
    rel_err = abs(lp - ref) / max(1.0, abs(ref))
    ok = rel_err < 1e-8
    print(f"CHECK log_pred quadrature: lp={lp:.12f} ref={ref:.12f} rel_err={rel_err:.3e} -> {'PASS' if ok else 'FAIL'}")
    return ok

def _run_pool(fn, tasks: list, workers: int) -> list:
    if workers <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, tasks))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--d-a", type=int, default=400)
    ap.add_argument("--n-mc", type=int, default=2000)
    ap.add_argument("--d-b", type=int, default=200)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--cutoff", type=float, default=1e-4)
    args = ap.parse_args()

    if args.check:
        sys.exit(0 if _check() else 1)

    assert _check(), "quadrature check failed"
    t_start = time.perf_counter()
    all_cases = {c["id"]: c for c in p16_cases()}

    # Worker-invariance check on Part B seeds 0-1 (1 vs 2 workers)
    c5 = all_cases["P16-C5"]
    c5_args = (c5["id"], int(c5["q"]), int(c5["budget_n"]), c5["sigma"].to(DT).tolist(),
               list(c5["topological_order"]), torch.stack([c["adj"].bool() for c in c5["candidates"]], dim=0).tolist())
    inv_tasks = [(*c5_args, s, 20, args.step, args.cutoff) for s in (0, 1)]
    r1 = _run_pool(_run_part_b_seed, inv_tasks, 1)
    r2 = _run_pool(_run_part_b_seed, inv_tasks, 2)
    for a, b in zip(r1, r2):
        assert a["metrics"] == b["metrics"] and a["j_chosen"] == b["j_chosen"], "worker invariance failed"

    # Part A: P16-C1 and P16-C5, seeds 0..19
    a_tasks = []
    for cid in ("P16-C1", "P16-C5"):
        c = all_cases[cid]
        base = (cid, int(c["q"]), int(c["budget_n"]), c["sigma"].to(DT).tolist(),
                list(c["topological_order"]), torch.stack([x["adj"].bool() for x in c["candidates"]], dim=0).tolist())
        a_tasks.extend([(*base, s, args.d_a, args.n_mc, args.cutoff) for s in range(20)])
    part_a_raw = _run_pool(_run_part_a_seed, a_tasks, args.workers)
    part_a_summary = {}
    p1_pass = True
    for cid in ("P16-C1", "P16-C5"):
        rows = [r for r in part_a_raw if r["case"] == cid]
        part_a_summary[cid] = {}
        for pol in ("random", "rate_two_stage", "posterior_rate_two_stage"):
            ev = [r["evals"][pol] for r in rows]
            all_ok = all(e["pass_4se"] for e in ev)
            p1_pass = p1_pass and all_ok
            part_a_summary[cid][pol] = {
                "mean_j_hat": sum(e["j_hat"] for e in ev) / len(ev),
                "mean_mc_err": sum(e["mc_err"] for e in ev) / len(ev),
                "min_margin_se": min(e["margin_se"] for e in ev),
                "all_pass_4se": all_ok,
            }

    # Part B: P16-C5, seeds 0..99
    b_tasks = [(*c5_args, s, args.d_b, args.step, args.cutoff) for s in range(100)]
    part_b_raw = _run_pool(_run_part_b_seed, b_tasks, args.workers)
    pols = ("observational", "random", "rate_oracle", "rate_two_stage", "posterior_rate_two_stage", "joint_bc_two_stage")
    part_b_summary = {}
    rnd_m = [r["metrics"]["random"]["mass"] for r in part_b_raw]
    obs_m = [r["metrics"]["observational"]["mass"] for r in part_b_raw]
    ts_m = [r["metrics"]["rate_two_stage"]["mass"] for r in part_b_raw]
    for p in pols:
        ms = [r["metrics"][p]["mass"] for r in part_b_raw]
        lbfs = [r["metrics"][p]["lbf"] for r in part_b_raw]
        m_mean, m_se = _BASE._mean_se(ms)
        l_mean, l_se = _BASE._mean_se(lbfs)
        part_b_summary[p] = {
            "mass_mean": m_mean, "mass_se": m_se,
            "map_acc": sum(r["metrics"][p]["map"] for r in part_b_raw) / len(part_b_raw),
            "z_vs_random": _BASE._paired_z(ms, rnd_m),
            "z_vs_obs": _BASE._paired_z(ms, obs_m),
            "z_vs_rate_two_stage": _BASE._paired_z(ms, ts_m),
            "lbf_mean": l_mean, "lbf_se": l_se,
        }

    rel_reds = sorted(r["rel_red"] for r in part_b_raw)
    med_rel_red = 0.5 * (rel_reds[49] + rel_reds[50])
    p4_ok = all(r["j_chosen"] <= r["j_bal"] + 1e-15 for r in part_b_raw)
    jb = part_b_summary["joint_bc_two_stage"]
    preds = {
        "P1": "HIT" if p1_pass else "MISS",
        "P2": "HIT" if jb["z_vs_rate_two_stage"] >= 2.0 else "MISS",
        "P3": "HIT" if jb["z_vs_random"] > -2.0 else "MISS",
        "P4": "HIT" if p4_ok else "MISS",
        "median_rel_j_reduction": med_rel_red,
    }
    wall_s = time.perf_counter() - t_start
    cpu_s = sum(r["cpu_s"] for r in part_a_raw) + sum(r["cpu_s"] for r in part_b_raw)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()

    res = {
        "issue": 2154, "library_sha": sha,
        "host": {"cpu": platform.processor(), "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__},
        "config": {"workers": args.workers, "d_a": args.d_a, "n_mc": args.n_mc, "d_b": args.d_b, "step": args.step, "cutoff": args.cutoff},
        "wall_s": wall_s, "cpu_s": cpu_s,
        "part_a": part_a_summary, "part_b": part_b_summary, "predictions": preds,
    }
    (ROOT / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# P16 W95 / RQ2: §309 Joint Bhattacharyya Bound — Falsification & C5 Pilot (#2154)", "",
        f"- **Host:** {res['host']['cpu']} ({res['host']['os']}); Python {res['host']['python']} / PyTorch {res['host']['torch']}",
        f"- **Library SHA:** `{sha}`",
        f"- **Config:** `workers={args.workers}` (1 thread/worker), `D_A={args.d_a}`, `MC={args.n_mc}`, `D_B={args.d_b}`, `step={args.step}`, `cutoff={args.cutoff}`",
        f"- **Wall time:** `{wall_s:.3f} s` | **Summed per-seed CPU:** `{cpu_s:.3f} s`",
        "- **Note:** Intervention log densities are common to all candidate graphs and omitted from `log_pred` (§309 (b)).",
        "", "## Part A — Falsification (seeds 0–19, 120 evaluations)", "",
        "| Case | Allocation | Mean Ĵ | Mean MC error | Min margin (SE) | 4-SE check |",
        "|---|---|---:|---:|---:|---|",
    ]
    for cid in ("P16-C1", "P16-C5"):
        for pol in ("random", "rate_two_stage", "posterior_rate_two_stage"):
            s = part_a_summary[cid][pol]
            lines.append(f"| {cid} | `{pol}` | {s['mean_j_hat']:.4f} | {s['mean_mc_err']:.4f} | {s['min_margin_se']:+.2f} | {'PASS' if s['all_pass_4se'] else 'FAIL'} |")
    lines += [
        "", "## Part B — Pilot Policy `joint_bc_two_stage` on P16-C5 (100 paired seeds)", "",
        "| Case | Mechanism (`n`) | Policy | True-graph mass ± SE | MAP = true | z vs random | z vs obs | z vs `rate_two_stage` | Mean log BF ± SE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in pols:
        s = part_b_summary[p]
        lines.append(
            f"| P16-C5 | tanh (100) | `{p}` | {s['mass_mean']:.4f} ± {s['mass_se']:.4f} | {s['map_acc']:.2f} "
            f"| {s['z_vs_random']:+.2f} | {s['z_vs_obs']:+.2f} | {s['z_vs_rate_two_stage']:+.2f} "
            f"| {s['lbf_mean']:+.2f} ± {s['lbf_se']:.2f} |"
        )
    lines += [
        "", "## Predictions", "",
        f"- **P1 (falsification, 120/120):** **{preds['P1']}**",
        f"- **P2 (W26 G2, z vs `rate_two_stage` ≥ +2):** **{preds['P2']}** (`z = {jb['z_vs_rate_two_stage']:+.2f}`)",
        f"- **P3 (no loss vs `random`, z > −2):** **{preds['P3']}** (`z = {jb['z_vs_random']:+.2f}`)",
        f"- **P4 (Ĵ_chosen ≤ Ĵ_balanced in 100/100):** **{preds['P4']}** (median relative reduction `{med_rel_red:.4f}`)",
    ]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"DONE wall={wall_s:.2f}s cpu={cpu_s:.2f}s preds={preds}")

if __name__ == "__main__":
    main()
