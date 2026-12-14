"""Run the frozen P14 BANKING77 / SmolLM2-135M data-selection benchmark (#1782)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import datasets
from huggingface_hub import hf_hub_download
import psutil
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.p14.cases import DATASET, DATASET_REV, MANIFEST, MODEL, MODEL_REV, SEED, freeze
import torchoed

DEFAULT_CACHE = ROOT.parent / ".sae-p14-w87" / "cache"
OUT_DIR = ROOT / "reports" / "p14-w87"
OUT_DIR_V2 = ROOT / "reports" / "p14-w87-v2"
EXPECTED_HASHES = {
    "pool": "1d37afe324b0b85e9e829b5467c8ffffd092bbb9ad9746984859ad2b8f85ddbb",
    "validation": "522d21cec2934699f9ea0bd8a981d6a4910c65df6349aeb5c9bd033df71544bb",
    "held_out": "91101fe80fbb87d28ecef8050bfc65a481494f6a910c453682df2254541e1a7f",
}
LABEL_TOKEN_START = 100
NUM_LABELS = 77
LORA_RANK = 4
SVD_DIM = 64
MAX_SEQ_LEN = 32


def _rss_mb() -> float:
    mem = psutil.Process(os.getpid()).memory_info()
    return float(getattr(mem, "peak_wset", mem.rss)) / (1024.0 * 1024.0)


def _tensor_le_sha256(t: torch.Tensor) -> str:
    raw = t.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
    return hashlib.sha256(raw).hexdigest()


def _logdet_obj(X: torch.Tensor, subset: torch.Tensor) -> float:
    Xs = X[subset]
    eye = torch.eye(X.shape[1], dtype=torch.float64)
    return float(torch.linalg.slogdet(eye + Xs.T @ Xs).logabsdet.item())


def _extract_features(cache_dir: Path, batch_size: int = 128) -> dict:
    feat_path = cache_dir / "smollm2_banking77_features.pt"
    if feat_path.exists():
        cached = torch.load(feat_path, map_location="cpu", weights_only=False)
        if cached.get("model_rev") == MODEL_REV and cached.get("dataset_rev") == DATASET_REV:
            return cached

    files = {
        split: hf_hub_download(
            DATASET,
            f"data/{split}-00000-of-00001.parquet",
            revision=DATASET_REV,
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
        for split in ("train", "test")
    }
    data = datasets.load_dataset("parquet", data_files=files, cache_dir=str(cache_dir))
    perm = torch.randperm(len(data["train"]), generator=torch.Generator().manual_seed(SEED))
    val_idx = perm[:1000].sort().values.tolist()
    pool_idx = perm[1000:21000].sort().values.tolist()

    splits = {
        "pool": (data["train"][pool_idx]["text"], torch.tensor(data["train"][pool_idx]["label"], dtype=torch.long)),
        "validation": (data["train"][val_idx]["text"], torch.tensor(data["train"][val_idx]["label"], dtype=torch.long)),
        "held_out": (list(data["test"]["text"]), torch.tensor(data["test"]["label"], dtype=torch.long)),
    }

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, cache_dir=str(cache_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, torch_dtype=torch.float32, cache_dir=str(cache_dir)
    )
    model.eval()
    W_label = model.get_output_embeddings().weight[LABEL_TOKEN_START : LABEL_TOKEN_START + NUM_LABELS].detach().float().clone()

    t0 = time.perf_counter()
    feats: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for name, (texts, _) in splits.items():
            chunks = []
            for start in range(0, len(texts), batch_size):
                enc = tokenizer(
                    texts[start : start + batch_size],
                    truncation=True,
                    max_length=MAX_SEQ_LEN,
                    padding=True,
                    return_tensors="pt",
                )
                out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                last_pos = enc["attention_mask"].sum(dim=1) - 1
                h = out.last_hidden_state[torch.arange(len(last_pos)), last_pos].to(torch.float32)
                chunks.append(h.cpu())
            feats[name] = torch.cat(chunks, dim=0).contiguous()
            print(f"[features] {name}: {tuple(feats[name].shape)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    extract_s = time.perf_counter() - t0

    payload = {
        "model_rev": MODEL_REV,
        "dataset_rev": DATASET_REV,
        "h_pool": feats["pool"],
        "y_pool": splits["pool"][1],
        "h_val": feats["validation"],
        "y_val": splits["validation"][1],
        "h_test": feats["held_out"],
        "y_test": splits["held_out"][1],
        "W_label": W_label,
        "extract_seconds": extract_s,
        "hashes": {
            "pool": _tensor_le_sha256(feats["pool"]),
            "validation": _tensor_le_sha256(feats["validation"]),
            "held_out": _tensor_le_sha256(feats["held_out"]),
        },
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, feat_path)
    return payload


def _select_diversity(h_pool: torch.Tensor, k: int) -> torch.Tensor:
    u = F.normalize(h_pool.to(torch.float64), p=2, dim=-1)
    mean_u = F.normalize(u.mean(dim=0, keepdim=True), p=2, dim=-1)[0]
    first = int(torch.argmax(u @ mean_u).item())
    chosen = [first]
    min_dist2 = (2.0 - 2.0 * (u @ u[first])).clamp_min(0.0)
    min_dist2[first] = -1.0
    for _ in range(1, k):
        nxt = int(torch.argmax(min_dist2).item())
        chosen.append(nxt)
        d2 = (2.0 - 2.0 * (u @ u[nxt])).clamp_min(0.0)
        min_dist2 = torch.minimum(min_dist2, d2)
        min_dist2[nxt] = -1.0
    return torch.tensor(chosen, dtype=torch.long)


def _select_gradient(
    h_pool: torch.Tensor,
    y_pool: torch.Tensor,
    h_val: torch.Tensor,
    y_val: torch.Tensor,
    W_label: torch.Tensor,
    k: int,
) -> torch.Tensor:
    g0 = torch.Generator().manual_seed(0)
    A0 = torch.randn(LORA_RANK, h_pool.shape[1], generator=g0, dtype=torch.float32) * (h_pool.shape[1] ** -0.5)

    def _per_example_grad(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(h @ W_label.T, dim=-1)
        probs[torch.arange(len(y)), y] -= 1.0
        ah = h @ A0.T
        return (probs[:, :, None] * ah[:, None, :]).reshape(len(y), -1)

    g_val = _per_example_grad(h_val, y_val).mean(dim=0, keepdim=True)
    g_pool = _per_example_grad(h_pool, y_pool)
    scores = F.cosine_similarity(g_pool, g_val, dim=-1)
    return torch.topk(scores, k).indices.to(torch.long)


def _train_and_eval(
    h_sub: torch.Tensor,
    y_sub: torch.Tensor,
    h_val: torch.Tensor,
    y_val: torch.Tensor,
    h_test: torch.Tensor,
    y_test: torch.Tensor,
    W_label: torch.Tensor,
    seed: int,
    *,
    batch_size: int = 8,
    max_steps: int = 250,
    lr: float = 1e-3,
) -> dict[str, float | int]:
    t0 = time.perf_counter()
    dim = h_sub.shape[1]
    gen = torch.Generator().manual_seed(seed)
    A = (torch.randn(LORA_RANK, dim, generator=gen, dtype=torch.float32) * (dim**-0.5)).requires_grad_(True)
    B = torch.zeros(NUM_LABELS, LORA_RANK, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.AdamW([A, B], lr=lr)

    order = torch.randperm(len(h_sub), generator=torch.Generator().manual_seed(seed))
    steps = 0
    for start in range(0, len(order), batch_size):
        if steps >= max_steps:
            break
        idx = order[start : start + batch_size]
        logits = h_sub[idx] @ (W_label + B @ A).T
        loss = F.cross_entropy(logits, y_sub[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1
    train_s = time.perf_counter() - t0

    with torch.inference_mode():
        W_eff = W_label + B @ A
        val_acc = float((h_val @ W_eff.T).argmax(dim=-1).eq(y_val).float().mean().item())
        test_acc = float((h_test @ W_eff.T).argmax(dim=-1).eq(y_test).float().mean().item())
    return {"train_seconds": train_s, "steps": steps, "val_acc": val_acc, "held_out_acc": test_acc}


def _train_linear_probe(
    z_sub: torch.Tensor,
    y_sub: torch.Tensor,
    z_val: torch.Tensor,
    y_val: torch.Tensor,
    z_test: torch.Tensor | None,
    y_test: torch.Tensor | None,
    alpha: float,
) -> dict[str, float]:
    t0 = time.perf_counter()
    W = torch.zeros((NUM_LABELS, z_sub.shape[1]), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((NUM_LABELS,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W, b], lr=1.0, max_iter=500, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-12,
    )

    def _closure():
        opt.zero_grad()
        loss = F.cross_entropy(z_sub @ W.T + b, y_sub) + 0.5 * alpha * W.square().sum()
        loss.backward()
        return loss

    opt.step(_closure)
    train_s = time.perf_counter() - t0
    with torch.inference_mode():
        val_acc = float((z_val @ W.T + b).argmax(dim=-1).eq(y_val).to(torch.float64).mean().item())
        test_acc = float("nan") if z_test is None or y_test is None else float(
            (z_test @ W.T + b).argmax(dim=-1).eq(y_test).to(torch.float64).mean().item()
        )
    return {"train_seconds": train_s, "val_acc": val_acc, "held_out_acc": test_acc}


def _run_v2(args: argparse.Namespace, data: dict, X_svd: torch.Tensor, svd_s: float, t_all: float) -> None:
    h_pool, y_pool = data["h_pool"], data["y_pool"]
    h_val, y_val = data["h_val"], data["y_val"]
    h_test, y_test = data["h_test"], data["y_test"]
    W_label = data["W_label"]
    for split, expected in EXPECTED_HASHES.items():
        actual = _tensor_le_sha256(data[{"pool": "h_pool", "validation": "h_val", "held_out": "h_test"}[split]])
        if actual != expected:
            raise RuntimeError(f"Cached feature hash mismatch for {split}: {actual} != {expected}")

    zp_raw = h_pool.to(torch.float64)
    mu = zp_raw.mean(dim=0, keepdim=True)
    sd = zp_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
    z_pool = (zp_raw - mu) / sd
    z_val = (h_val.to(torch.float64) - mu) / sd
    z_test = (h_test.to(torch.float64) - mu) / sd

    # Choose alpha once on validation (random k=2000 seed 0; ties -> larger alpha)
    tune_sub = torch.randperm(len(h_pool), generator=torch.Generator().manual_seed(0))[:2000]
    alpha_table: list[dict] = []
    best_alpha, best_val = 1e-4, -1.0
    for alpha in (1e-4, 1e-3, 1e-2, 1e-1):
        tr = _train_linear_probe(z_pool[tune_sub], y_pool[tune_sub], z_val, y_val, None, None, alpha)
        alpha_table.append({"alpha": alpha, "val_acc": tr["val_acc"], "train_seconds": tr["train_seconds"]})
        print(f"[v2 alpha] alpha={alpha:g} val_acc={tr['val_acc']:.4f} ({tr['train_seconds']:.2f}s)", flush=True)
        if tr["val_acc"] >= best_val:
            best_val, best_alpha = tr["val_acc"], alpha
    print(f"[v2 alpha] selected alpha={best_alpha:g} (val_acc={best_val:.4f})", flush=True)

    runs: list[dict] = []
    # Reference 1: zero_shot (W=0, b=0 -> constant class 0)
    zs_val = float(y_val.eq(0).to(torch.float64).mean().item())
    zs_test = float(y_test.eq(0).to(torch.float64).mean().item())
    runs.append({"method": "zero_shot", "k": 0, "seed": None, "psi": 0.0, "selection_seconds": 0.0,
                 "training_seconds": 0.0, "held_out_acc": zs_test, "val_acc": zs_val, "peak_rss_mb": _rss_mb()})

    # Reference 2: full_pool (all 9,003) + sanity gate (>= 0.13)
    full_psi = _logdet_obj(X_svd, torch.arange(len(h_pool), dtype=torch.long))
    tr_full = _train_linear_probe(z_pool, y_pool, z_val, y_val, z_test, y_test, best_alpha)
    print(f"[v2 full_pool] held_out={tr_full['held_out_acc']:.4f} val={tr_full['val_acc']:.4f} ({tr_full['train_seconds']:.2f}s)", flush=True)
    if tr_full["held_out_acc"] < 0.13:
        raise RuntimeError(f"Sanity gate failed: full_pool held_out_acc={tr_full['held_out_acc']:.4f} < 0.13")
    runs.append({"method": "full_pool", "k": len(h_pool), "seed": None, "psi": full_psi, "selection_seconds": 0.0,
                 "training_seconds": tr_full["train_seconds"], "held_out_acc": tr_full["held_out_acc"],
                 "val_acc": tr_full["val_acc"], "peak_rss_mb": _rss_mb()})

    for k in (500, 2000):
        det_subsets: dict[str, tuple[torch.Tensor, float]] = {}
        t0 = time.perf_counter()
        det_subsets["diversity"] = (_select_diversity(h_pool, k), time.perf_counter() - t0)
        t0 = time.perf_counter()
        det_subsets["gradient"] = (_select_gradient(h_pool, y_pool, h_val, y_val, W_label, k), time.perf_counter() - t0)
        t0 = time.perf_counter()
        det_subsets["logdet"] = (torchoed.select_subset(X_svd, k, ridge=1.0, criterion="D")["subset"].to(torch.long), time.perf_counter() - t0)

        for seed in (0, 1, 2):
            t0 = time.perf_counter()
            sub = torch.randperm(len(h_pool), generator=torch.Generator().manual_seed(seed))[:k]
            sel_s = time.perf_counter() - t0
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, best_alpha)
            runs.append({"method": "random", "k": k, "seed": seed, "psi": _logdet_obj(X_svd, sub),
                         "selection_seconds": sel_s, "training_seconds": tr["train_seconds"],
                         "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], "peak_rss_mb": _rss_mb()})
        for method in ("diversity", "gradient", "logdet"):
            sub, sel_s = det_subsets[method]
            tr = _train_linear_probe(z_pool[sub], y_pool[sub], z_val, y_val, z_test, y_test, best_alpha)
            runs.append({"method": method, "k": k, "seed": None, "psi": _logdet_obj(X_svd, sub),
                         "selection_seconds": sel_s, "training_seconds": tr["train_seconds"],
                         "held_out_acc": tr["held_out_acc"], "val_acc": tr["val_acc"], "peak_rss_mb": _rss_mb()})
            print(f"[v2 k={k}] {method:10s} held_out={tr['held_out_acc']:.4f} val={tr['val_acc']:.4f} ({tr['train_seconds']:.2f}s)", flush=True)

    total_s = time.perf_counter() - t_all
    main_sha = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=str(ROOT), text=True).strip()
    env = {"cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()), "torch_threads": args.threads,
           "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "datasets": datasets.__version__, "main_sha": main_sha}
    OUT_DIR_V2.mkdir(parents=True, exist_ok=True)
    output = {"protocol": "v2", "environment": env, "feature_hashes_sha256_f32le": EXPECTED_HASHES,
              "alpha_tuning": alpha_table, "selected_alpha": best_alpha, "svd_seconds": svd_s,
              "total_wall_seconds": total_s, "runs": runs}
    (OUT_DIR_V2 / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"v2 done in {total_s:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--protocol", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t_all = time.perf_counter()

    # 1. Integrity check against frozen manifest
    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if freeze(str(args.cache_dir)) != saved["protocol"]:
        raise RuntimeError("Frozen P14 manifest mismatch; aborting.")
    print("[integrity] PASS", flush=True)

    # 2. Features (frozen backbone, computed once)
    data = _extract_features(args.cache_dir)
    h_pool, y_pool = data["h_pool"], data["y_pool"]
    h_val, y_val = data["h_val"], data["y_val"]
    h_test, y_test = data["h_test"], data["y_test"]
    W_label = data["W_label"]

    # Top-64 principal directions of L2-normalised centred pool features (float64)
    t_svd = time.perf_counter()
    u_pool = F.normalize(h_pool.to(torch.float64), p=2, dim=-1)
    u_centered = u_pool - u_pool.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(u_centered, full_matrices=False)
    X_svd = (u_centered @ Vh[:SVD_DIM].T).contiguous()
    svd_s = time.perf_counter() - t_svd
    print(f"[svd] X_svd={tuple(X_svd.shape)} ({svd_s:.2f}s)", flush=True)

    if args.protocol == "v2":
        _run_v2(args, data, X_svd, svd_s, t_all)
        return

    runs: list[dict] = []

    # Reference 1: zero-shot (B = 0, no training)
    with torch.inference_mode():
        zs_val = float((h_val @ W_label.T).argmax(dim=-1).eq(y_val).float().mean().item())
        zs_test = float((h_test @ W_label.T).argmax(dim=-1).eq(y_test).float().mean().item())
    runs.append(
        {
            "method": "zero_shot",
            "k": 0,
            "seed": None,
            "psi": 0.0,
            "selection_seconds": 0.0,
            "training_seconds": 0.0,
            "steps": 0,
            "held_out_acc": zs_test,
            "val_acc": zs_val,
            "peak_rss_mb": _rss_mb(),
        }
    )

    # Reference 2: full pool (all 9,003, 250-step cap)
    full_idx = torch.arange(len(h_pool), dtype=torch.long)
    full_psi = _logdet_obj(X_svd, full_idx)
    for seed in (0, 1, 2):
        tr = _train_and_eval(h_pool, y_pool, h_val, y_val, h_test, y_test, W_label, seed)
        runs.append(
            {
                "method": "full_pool",
                "k": len(h_pool),
                "seed": seed,
                "psi": full_psi,
                "selection_seconds": 0.0,
                "training_seconds": tr["train_seconds"],
                "steps": tr["steps"],
                "held_out_acc": tr["held_out_acc"],
                "val_acc": tr["val_acc"],
                "peak_rss_mb": _rss_mb(),
            }
        )

    # 4 methods x 2 k x 3 seeds
    for k in (500, 2000):
        # Deterministic selectors run once per k
        det_subsets: dict[str, tuple[torch.Tensor, float]] = {}

        t0 = time.perf_counter()
        det_subsets["diversity"] = (_select_diversity(h_pool, k), time.perf_counter() - t0)
        print(f"[select] diversity k={k} ({det_subsets['diversity'][1]:.2f}s)", flush=True)

        t0 = time.perf_counter()
        det_subsets["gradient"] = (_select_gradient(h_pool, y_pool, h_val, y_val, W_label, k), time.perf_counter() - t0)
        print(f"[select] gradient k={k} ({det_subsets['gradient'][1]:.2f}s)", flush=True)

        t0 = time.perf_counter()
        res_ld = torchoed.select_subset(X_svd, k, ridge=1.0, criterion="D")
        det_subsets["logdet"] = (res_ld["subset"].to(torch.long), time.perf_counter() - t0)
        print(f"[select] logdet k={k} ({det_subsets['logdet'][1]:.2f}s)", flush=True)

        for method in ("random", "diversity", "gradient", "logdet"):
            for seed in (0, 1, 2):
                if method == "random":
                    t0 = time.perf_counter()
                    sub = torch.randperm(len(h_pool), generator=torch.Generator().manual_seed(seed))[:k]
                    sel_s = time.perf_counter() - t0
                else:
                    sub, sel_s = det_subsets[method]
                psi = _logdet_obj(X_svd, sub)
                tr = _train_and_eval(h_pool[sub], y_pool[sub], h_val, y_val, h_test, y_test, W_label, seed)
                runs.append(
                    {
                        "method": method,
                        "k": k,
                        "seed": seed,
                        "psi": psi,
                        "selection_seconds": sel_s,
                        "training_seconds": tr["train_seconds"],
                        "steps": tr["steps"],
                        "held_out_acc": tr["held_out_acc"],
                        "val_acc": tr["val_acc"],
                        "peak_rss_mb": _rss_mb(),
                    }
                )

    total_s = time.perf_counter() - t_all
    main_sha = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=str(ROOT), text=True).strip()
    env = {
        "cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()),
        "torch_threads": args.threads,
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "main_sha": main_sha,
    }
    output = {
        "environment": env,
        "feature_hashes_sha256_f32le": data["hashes"],
        "extract_seconds": data["extract_seconds"],
        "svd_seconds": svd_s,
        "total_wall_seconds": total_s,
        "runs": runs,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    # Print summary table for quick inspection
    print("\n=== SUMMARY ===", flush=True)
    for k in (500, 2000):
        print(f"k={k}:")
        for m in ("random", "diversity", "gradient", "logdet"):
            rs = [r for r in runs if r["method"] == m and r["k"] == k]
            accs = [r["held_out_acc"] for r in rs]
            psis = [r["psi"] for r in rs]
            print(
                f"  {m:10s} acc={statistics.mean(accs):.4f} +/- {statistics.stdev(accs):.4f} "
                f"psi={statistics.mean(psis):.3f} sel={rs[0]['selection_seconds']:.2f}s"
            )
    print(f"total_wall_seconds={total_s:.2f}s", flush=True)


if __name__ == "__main__":
    main()
