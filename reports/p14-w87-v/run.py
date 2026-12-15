"""V-optimal selection (§219) on frozen BANKING77 protocol v2 (#1854)."""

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
    DEFAULT_CACHE, EXPECTED_HASHES, OUT_DIR_V2, SVD_DIM,
    _extract_features, _logdet_obj, _rss_mb, _tensor_le_sha256, _train_linear_probe,
)
import torchoed

OUT_DIR = ROOT / "reports" / "p14-w87-v"
REF_GROUPS = ROOT / "reports" / "p14-w87-groups" / "results.json"


def _phi_v(X: torch.Tensor, sub: torch.Tensor, B: torch.Tensor, ridge: float = 1.0) -> float:
    Xs = X[sub]
    d = X.shape[1]
    M = Xs.T @ Xs + ridge * torch.eye(d, dtype=X.dtype)
    L = torch.linalg.cholesky(0.5 * (M + M.T))
    return float(torch.cholesky_solve(B, L).diagonal().sum().item())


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
    B = (X_svd.T @ X_svd) / float(X_svd.shape[0])
    row_norm2 = X_svd.square().sum(dim=1)
    pool_norm2_mean = float(row_norm2.mean().item())

    zp = h_pool.to(torch.float64)
    mu, sd = zp.mean(dim=0, keepdim=True), zp.std(dim=0, keepdim=True).clamp_min(1e-6)
    z_pool, z_val, z_test = (zp - mu) / sd, (h_val.to(torch.float64) - mu) / sd, (h_test.to(torch.float64) - mu) / sd

    runs: list[dict] = []

    def _rec(method: str, k: int, seed: int | None, sub: torch.Tensor, sel_s: float,
             lower: float | None = None, gap: float | None = None) -> None:
        tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, alpha)
        row = {
            "method": method, "k": k, "seed": seed, "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"],
            "phi_v": _phi_v(X_svd, sub, B), "psi": _logdet_obj(X_svd, sub),
            "lower": lower, "gap": gap, "selection_seconds": sel_s, "training_seconds": tr["train_seconds"],
            "peak_rss_mb": _rss_mb(), "distinct_intents": int(torch.unique(y_pool[sub]).numel()),
            "rel_mean_norm2": float(row_norm2[sub].mean().item()) / pool_norm2_mean,
        }
        runs.append(row)
        print(f"  k={k} {method:7s} seed={str(seed):4s} test={row['held_out_acc']:.4f} val={row['val_acc']:.4f} "
              f"phi_v={row['phi_v']:.6f} psi={row['psi']:.2f} norm2={row['rel_mean_norm2']:.3f} "
              f"intents={row['distinct_intents']} sel={sel_s:.2f}s", flush=True)

    for k in (500, 2000):
        for seed in (0, 1, 2):
            t0 = time.perf_counter()
            sub = torch.randperm(len(X_svd), generator=torch.Generator().manual_seed(seed))[:k].to(torch.long)
            _rec("random", k, seed, sub, time.perf_counter() - t0)
        t0 = time.perf_counter()
        sub = torchoed.select_subset(X_svd, k, ridge=1.0, criterion="D")["subset"].to(torch.long)
        _rec("logdet", k, None, sub, time.perf_counter() - t0)
        t0 = time.perf_counter()
        res = torchoed.select_subset(X_svd, k, ridge=1.0, criterion="V", B=B)
        _rec("v_opt", k, None, res["subset"].to(torch.long), time.perf_counter() - t0,
             float(res["lower"]), float(res["loss"]))

    ref = {(r["method"], r["k"], r["seed"]): (r["held_out_acc"], r["val_acc"])
           for r in json.loads(REF_GROUPS.read_text(encoding="utf-8"))["runs"] if r["method"] in ("random", "logdet")}
    for r in runs:
        key = (r["method"], r["k"], r["seed"])
        if key in ref and (r["held_out_acc"], r["val_acc"]) != ref[key]:
            raise RuntimeError(f"Mismatch vs #1839 for {key}: got {(r['held_out_acc'], r['val_acc'])}, expected {ref[key]}")

    total_s = time.perf_counter() - t_all
    main_sha = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=str(ROOT), text=True).strip()
    out = {
        "protocol": "v2", "selected_alpha": alpha, "pool_mean_norm2": pool_norm2_mean, "total_wall_seconds": total_s,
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
