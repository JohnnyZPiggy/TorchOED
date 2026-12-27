"""L14 P5 bounded check: per-method validation-only alpha re-selection at k=2000 (#2403)."""
from __future__ import annotations
import hashlib, json, platform, statistics, subprocess, sys, time
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import torchoed

CACHE, OUT_DIR = ROOT.parent / ".sae-p14-w87" / "cache", Path(__file__).resolve().parent
K, SVD_DIM, SEEDS, ALPHAS = 2000, 64, (0, 1, 2, 3, 4), (1e-4, 1e-3, 1e-2, 1e-1)
CASES = [
    ("smollm2_banking77", "smollm2_banking77_features.pt", 77, {"logdet": "-", "diversity": "-"}),
    ("smollm2_clinc150", "smollm2_clinc150_features.pt", 150, {"logdet": "-", "diversity": "-"}),
    ("smollm2_dbpedia14", "smollm2_dbpedia14_features.pt", 14, {"logdet": "-", "diversity": "-"}),
    ("smollm2_ledgar", "smollm2_ledgar_features.pt", 100, {"logdet": "-", "diversity": "-"}),
    ("minilm_banking77", "minilm_banking77_features.pt", 77, {"logdet": "-", "diversity": "+"}),
    ("minilm_ledgar", "minilm_ledgar_features.pt", 100, {"logdet": "-", "diversity": "-"}),
]


def _sha256_f32le(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()


def _select_diversity(h_pool: torch.Tensor, k: int) -> torch.Tensor:
    u = F.normalize(h_pool.to(torch.float64), p=2, dim=-1)
    first = int(torch.argmax(u @ F.normalize(u.mean(0, keepdim=True), p=2, dim=-1)[0]).item())
    chosen, min_d2 = [first], (2.0 - 2.0 * (u @ u[first])).clamp_min(0.0)
    min_d2[first] = -1.0
    for _ in range(1, k):
        nxt = int(torch.argmax(min_d2).item())
        chosen.append(nxt)
        min_d2 = torch.minimum(min_d2, (2.0 - 2.0 * (u @ u[nxt])).clamp_min(0.0))
        min_d2[nxt] = -1.0
    return torch.tensor(chosen, dtype=torch.long)


def _train_probe(z_sub, y_sub, z_val, y_val, z_test, y_test, alpha: float, n_cls: int) -> tuple[float, float]:
    W = torch.zeros((n_cls, z_sub.shape[1]), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((n_cls,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=500, history_size=20,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-12)
    def _closure():
        opt.zero_grad()
        loss = F.cross_entropy(z_sub @ W.T + b, y_sub) + 0.5 * alpha * W.square().sum()
        loss.backward()
        return loss
    opt.step(_closure)
    with torch.inference_mode():
        va = float((z_val @ W.T + b).argmax(-1).eq(y_val).to(torch.float64).mean().item())
        te = float((z_test @ W.T + b).argmax(-1).eq(y_test).to(torch.float64).mean().item()) if z_test is not None else float("nan")
    return va, te


def _tune_and_eval(z_sub, y_sub, z_val, y_val, z_test, y_test, n_cls: int) -> dict:
    best_a, best_v, grid = ALPHAS[0], -1.0, []
    for a in ALPHAS:
        va, _ = _train_probe(z_sub, y_sub, z_val, y_val, None, None, a, n_cls)
        grid.append({"alpha": a, "val_acc": va})
        if va >= best_v:
            best_v, best_a = va, a
    va_f, te_f = _train_probe(z_sub, y_sub, z_val, y_val, z_test, y_test, best_a, n_cls)
    return {"selected_alpha": best_a, "val_acc": va_f, "held_out_acc": te_f, "val_grid": grid}


def main() -> None:
    torch.set_num_threads(4)
    w0, c0 = time.perf_counter(), time.process_time()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(ROOT), text=True).strip())
    results = {}
    for cid, fname, n_cls, ref_signs in CASES:
        d = torch.load(CACHE / fname, map_location="cpu", weights_only=False)
        hp, yp, hv, yv, ht, yt = d["h_pool"], d["y_pool"], d["h_val"], d["y_val"], d["h_test"], d["y_test"]
        zp_raw = hp.to(torch.float64)
        mu, sd = zp_raw.mean(0, keepdim=True), zp_raw.std(0, keepdim=True).clamp_min(1e-6)
        zp, zv, zt = (zp_raw - mu) / sd, (hv.to(torch.float64) - mu) / sd, (ht.to(torch.float64) - mu) / sd
        uc = F.normalize(hp.to(torch.float64), p=2, dim=-1)
        uc = uc - uc.mean(0, keepdim=True)
        _, _, Vh = torch.linalg.svd(uc, full_matrices=False)
        X_svd = (uc @ Vh[:SVD_DIM].T).contiguous()
        rand_runs = [
            {"seed": s, **_tune_and_eval(zp[sub], yp[sub], zv, yv, zt, yt, n_cls)}
            for s in SEEDS
            for sub in (torch.randperm(len(hp), generator=torch.Generator().manual_seed(s))[:K],)
        ]
        r_accs = [r["held_out_acc"] for r in rand_runs]
        r_mean, r_se = statistics.mean(r_accs), statistics.stdev(r_accs) / (len(r_accs) ** 0.5)
        methods = {}
        for mname, sub in (
            ("logdet", torchoed.select_subset(X_svd, K, ridge=1.0, criterion="D")["subset"].to(torch.long)),
            ("diversity", _select_diversity(hp, K)),
        ):
            ev = _tune_and_eval(zp[sub], yp[sub], zv, yv, zt, yt, n_cls)
            gap = ev["held_out_acc"] - r_mean
            obs_sign = "-" if gap < 0.0 else "+"
            methods[mname] = {**ev, "gap_vs_random": gap, "observed_sign": obs_sign,
                              "cutoff_sign": ref_signs[mname], "sign_unchanged": obs_sign == ref_signs[mname]}
        results[cid] = {
            "feature_hashes": {"pool": _sha256_f32le(hp), "val": _sha256_f32le(hv), "test": _sha256_f32le(ht)},
            "random_mean": r_mean, "random_se": r_se, "random_runs": rand_runs, "methods": methods,
        }
        print(f"[{cid}] rand={r_mean:.4f}+/-{r_se:.4f} | " + " | ".join(
            f"{m}: a={v['selected_alpha']:g} acc={v['held_out_acc']:.4f} gap={v['gap_vs_random']:+.4f} ({v['observed_sign']})"
            for m, v in methods.items()), flush=True)
    out = {
        "git_sha": sha, "dirty_tree": dirty, "k": K, "seeds": list(SEEDS), "alphas": list(ALPHAS),
        "wall_seconds": time.perf_counter() - w0, "cpu_seconds": time.process_time() - c0,
        "environment": {"cpu": "AMD Ryzen 7 4800H", "processor": platform.processor(), "threads": 4,
                        "python": platform.python_version(), "torch": torch.__version__},
        "cases": results,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"DONE wall={out['wall_seconds']:.1f}s cpu={out['cpu_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
