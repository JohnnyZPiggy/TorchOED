"""Unsupervised cluster-quota logdet selection (§259/§263) on frozen BANKING77 protocol v2 (#1839)."""

from __future__ import annotations

import argparse, json, os, platform, subprocess, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.p14.cases import MANIFEST, freeze
from benchmarks.p14.run import (
    DEFAULT_CACHE, EXPECTED_HASHES, NUM_LABELS, OUT_DIR_V2, SVD_DIM,
    _extract_features, _logdet_obj, _rss_mb, _tensor_le_sha256, _train_linear_probe,
)
import torchoed
from torchoed.selection import select_subset_greedy, select_subset_groups
OUT_DIR = ROOT / "reports" / "p14-w87-groups"


def _kmeans_pp_lloyd(X: torch.Tensor, c: int, seed: int, max_iter: int = 100) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    centers = torch.empty((c, X.shape[1]), dtype=X.dtype)
    idx0 = int(torch.randint(0, n, (1,), generator=g).item())
    centers[0] = X[idx0]
    min_d2 = (X - centers[0]).square().sum(dim=1)
    for j in range(1, c):
        probs = min_d2.clamp_min(0.0)
        tot = float(probs.sum().item())
        nxt = int(torch.multinomial(probs / tot, 1, generator=g).item()) if tot > 0.0 else int(torch.randint(0, n, (1,), generator=g).item())
        centers[j] = X[nxt]
        d2 = (X - centers[j]).square().sum(dim=1)
        min_d2 = torch.minimum(min_d2, d2)
    labels = torch.full((n,), -1, dtype=torch.int64)
    for _ in range(max_iter):
        new_labels = torch.cdist(X, centers).argmin(dim=1).to(torch.int64)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        counts = torch.bincount(labels, minlength=c)
        for j in range(c):
            if counts[j] > 0:
                centers[j] = X[labels == j].mean(dim=0)
    return labels


def _largest_remainder_quotas(groups: torch.Tensor, c: int, k: int) -> torch.Tensor:
    counts = torch.bincount(groups, minlength=c)
    exact = counts.to(torch.float64) * (float(k) / float(groups.numel()))
    q = torch.floor(exact).to(torch.int64)
    rem = k - int(q.sum().item())
    if rem > 0:
        frac = exact - q.to(torch.float64)
        order = sorted(range(c), key=lambda g: (-float(frac[g].item()), g))
        for g in order:
            if rem == 0:
                break
            if q[g] < counts[g]:
                q[g] += 1
                rem -= 1
    return q


def _select_random_stratified(groups: torch.Tensor, quotas: torch.Tensor, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    parts = []
    for g_id, q_g in enumerate(quotas.tolist()):
        if q_g > 0:
            idx = torch.nonzero(groups == g_id, as_tuple=False).squeeze(1)
            parts.append(idx[torch.randperm(idx.numel(), generator=gen)[:q_g]])
    return torch.cat(parts).to(torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    t_all = time.perf_counter()

    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if freeze(str(args.cache_dir)) != saved["protocol"]:
        raise RuntimeError("Frozen P14 manifest mismatch")
    alpha = float(json.loads((OUT_DIR_V2 / "results.json").read_text(encoding="utf-8"))["selected_alpha"])
    data = _extract_features(args.cache_dir)
    for split, expected in EXPECTED_HASHES.items():
        actual = _tensor_le_sha256(data[{"pool": "h_pool", "validation": "h_val", "held_out": "h_test"}[split]])
        if actual != expected:
            raise RuntimeError(f"Feature hash mismatch for {split}")

    h_pool, y_pool = data["h_pool"], data["y_pool"]
    h_val, y_val, h_test, y_test = data["h_val"], data["y_val"], data["h_test"], data["y_test"]
    u_pool = F.normalize(h_pool.to(torch.float64), p=2, dim=-1)
    u_c = u_pool - u_pool.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(u_c, full_matrices=False)
    X_svd = (u_c @ Vh[:SVD_DIM].T).contiguous()
    X_km = (X_svd - X_svd.mean(dim=0, keepdim=True)) / X_svd.std(dim=0, keepdim=True).clamp_min(1e-6)

    zp = h_pool.to(torch.float64)
    mu, sd = zp.mean(dim=0, keepdim=True), zp.std(dim=0, keepdim=True).clamp_min(1e-6)
    z_pool, z_val, z_test = (zp - mu) / sd, (h_val.to(torch.float64) - mu) / sd, (h_test.to(torch.float64) - mu) / sd

    clusters = {}
    for seed in (0, 1, 2):
        t0 = time.perf_counter()
        clusters[seed] = _kmeans_pp_lloyd(X_km, NUM_LABELS, seed, max_iter=100)
        print(f"[kmeans] seed={seed} nonempty={int((torch.bincount(clusters[seed], minlength=NUM_LABELS) > 0).sum())} ({time.perf_counter()-t0:.2f}s)", flush=True)

    runs: list[dict] = []

    def _rec(method: str, k: int, seed: int | None, sub: torch.Tensor, sel_s: float, psi: float, upper: float | None) -> None:
        tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, alpha)
        row = {
            "method": method, "k": k, "seed": seed, "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"],
            "psi": psi, "upper": upper, "value_over_upper": None if upper is None else psi / upper,
            "selection_seconds": sel_s, "training_seconds": tr["train_seconds"],
            "peak_rss_mb": _rss_mb(), "distinct_intents": int(torch.unique(y_pool[sub]).numel()),
        }
        runs.append(row)
        print(f"  k={k} {method:17s} seed={str(seed):4s} test={row['held_out_acc']:.4f} val={row['val_acc']:.4f} psi={psi:.2f} intents={row['distinct_intents']} sel={sel_s:.2f}s", flush=True)

    for k in (500, 2000):
        for seed in (0, 1, 2):
            t0 = time.perf_counter()
            sub = torch.randperm(len(X_svd), generator=torch.Generator().manual_seed(seed))[:k].to(torch.long)
            _rec("random", k, seed, sub, time.perf_counter() - t0, _logdet_obj(X_svd, sub), None)
        for seed in (0, 1, 2):
            q = _largest_remainder_quotas(clusters[seed], NUM_LABELS, k)
            t0 = time.perf_counter()
            sub = _select_random_stratified(clusters[seed], q, seed)
            _rec("random_stratified", k, seed, sub, time.perf_counter() - t0, _logdet_obj(X_svd, sub), None)
        t0 = time.perf_counter()
        sub = torchoed.select_subset(X_svd, k, ridge=1.0, criterion="D")["subset"].to(torch.long)
        _rec("logdet", k, None, sub, time.perf_counter() - t0, _logdet_obj(X_svd, sub), None)
        for seed in (0, 1, 2):
            q = _largest_remainder_quotas(clusters[seed], NUM_LABELS, k)
            t0 = time.perf_counter()
            res = select_subset_groups(X_svd, k, clusters[seed], q, ridge=1.0)
            _rec("logdet_groups", k, seed, res["subset"].to(torch.long), time.perf_counter() - t0, float(res["value"]), float(res["upper"]))
        for seed in (0, 1, 2):
            q = _largest_remainder_quotas(clusters[seed], NUM_LABELS, k)
            t0 = time.perf_counter()
            res = select_subset_greedy(X_svd, k, ridge=1.0, method="lazy", groups=clusters[seed], quotas=q)
            _rec("lazy_groups", k, seed, res["subset"].to(torch.long), time.perf_counter() - t0, float(res["objective"]), float(res["upper"]))

    total_s = time.perf_counter() - t_all
    main_sha = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=str(ROOT), text=True).strip()
    out = {
        "protocol": "v2", "selected_alpha": alpha, "clusters_c": NUM_LABELS, "total_wall_seconds": total_s,
        "environment": {
            "cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()), "torch_threads": args.threads,
            "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": transformers.__version__, "main_sha": main_sha,
        },
        "runs": runs,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {total_s:.2f}s -> {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
