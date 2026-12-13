"""DAD location finding with Adam state continuity across the three training stages."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import pathlib
import platform
import time

import torch
import torch.nn as nn

from torchoed.bayes import policy_eig_bounds
from torchoed.solvers.policy import spce_policy_design

# Model constants (Foster et al. 2021, arXiv:2103.02438, Appendix C.1)
K_SOURCES = 2
DIM = 2
BASE_SIGNAL = 0.1       # b = 10^-1
MAX_SIGNAL = 1e-4       # m = 10^-4
ALPHA = 1.0             # alpha_1 = alpha_2 = 1
NOISE_SCALE = 0.5       # sigma = 0.5
LOG_NORM_CONST = math.log(NOISE_SCALE * math.sqrt(2.0 * math.pi))

# Published Table 1 values (T = 30, L = 5e5, n = 2048 rollouts, +/- 1 s.e.)
PUBLISHED = {
    "citation": "Foster, Ivanova, Malik, Rainforth (ICML 2021, arXiv:2103.02438), Section 6.1 Table 1 & Appendix C.1",
    "T": 30,
    "L_eval": 500_000,
    "n_eval": 2048,
    "se_definition": "+/- 1 s.e. estimated over 2048 rollouts",
    "dad_spce": 10.926,
    "dad_spce_se": 0.036,
    "dad_snmc": 12.382,
    "dad_snmc_se": 0.095,
    "random_spce": 8.303,
    "random_spce_se": 0.043,
    "random_snmc": 8.322,
    "random_snmc_se": 0.045,
    "fixed_trained_spce": 8.838,
    "fixed_trained_spce_se": 0.039,
    "fixed_trained_snmc": 8.914,
    "fixed_trained_snmc_se": 0.038,
}


def _log_mu(theta: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    th = theta.reshape(*theta.shape[:-1], K_SOURCES, DIM)
    diff = th - xi.unsqueeze(-2)
    sq_dist = (diff * diff).sum(dim=-1)
    mu = BASE_SIGNAL + (ALPHA / (MAX_SIGNAL + sq_dist)).sum(dim=-1)
    return torch.log(mu)


def make_model(device: torch.device, dtype: torch.dtype):
    def prior_sample(n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        return torch.randn((n, K_SOURCES * DIM), generator=gen, device=device, dtype=dtype)

    def simulate(theta0: torch.Tensor, xi: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        mean = _log_mu(theta0, xi).unsqueeze(-1)
        eps = torch.randn(mean.shape, generator=gen, device=mean.device, dtype=mean.dtype)
        return mean + NOISE_SCALE * eps

    def log_likelihood(y: torch.Tensor, theta_all: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        mean = _log_mu(theta_all, xi.unsqueeze(1))
        z = (y - mean) / NOISE_SCALE
        return -0.5 * (z * z) - LOG_NORM_CONST

    return prior_sample, simulate, log_likelihood


class DADLocationPolicy(nn.Module):
    """Permutation-invariant sum-pooled encoder + linear emitter (Appendix C.1)."""

    def __init__(self, hidden_dim: int = 256, encoding_dim: int = 16):
        super().__init__()
        self.encoding_dim = encoding_dim
        self.encoder = nn.Sequential(
            nn.Linear(DIM + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, encoding_dim),
        )
        self.emitter = nn.Linear(encoding_dim, DIM)

    def forward(self, xi_hist: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        n = xi_hist.shape[0]
        if xi_hist.shape[1] == 0:
            r = torch.zeros((n, self.encoding_dim), device=xi_hist.device, dtype=xi_hist.dtype)
        else:
            r = self.encoder(torch.cat([xi_hist, y_hist], dim=-1)).sum(dim=1)
        return self.emitter(r)


class RandomPolicy(nn.Module):
    def __init__(self, generator: torch.Generator | None = None):
        super().__init__()
        self.generator = generator

    def forward(self, xi_hist: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        return torch.randn((xi_hist.shape[0], DIM), generator=self.generator, device=xi_hist.device, dtype=xi_hist.dtype)


class FixedGridPolicy(nn.Module):
    """Deterministic 6x5 grid on [-2, 2]^2 (30 points)."""

    def __init__(self, T: int):
        super().__init__()
        xs = torch.linspace(-2.0, 2.0, 6, dtype=torch.float64)
        ys = torch.linspace(-2.0, 2.0, 5, dtype=torch.float64)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)[:T]
        self.register_buffer("grid", grid)

    def forward(self, xi_hist: torch.Tensor, y_hist: torch.Tensor) -> torch.Tensor:
        t = xi_hist.shape[1]
        return self.grid[t].to(device=xi_hist.device, dtype=xi_hist.dtype).unsqueeze(0).expand(xi_hist.shape[0], -1)


def eval_policy_chunked(
    policy: nn.Module,
    *,
    T: int,
    L: int,
    n_eval: int,
    chunk: int,
    device: torch.device,
    seed: int,
) -> dict[str, float | int]:
    """Exact float64 policy_eig_bounds aggregated across independent chunks."""
    prior_sample, simulate, log_likelihood = make_model(device, torch.float64)
    gen = torch.Generator(device=device).manual_seed(seed)
    chunks: list[tuple[int, dict[str, float]]] = []
    remaining = n_eval
    t0 = time.perf_counter()
    with torch.no_grad():
        while remaining > 0:
            nc = min(chunk, remaining)
            ev = policy_eig_bounds(
                policy, simulate, log_likelihood, prior_sample,
                T=T, L=L, n=nc, generator=gen,
            )
            chunks.append((nc, ev))
            remaining -= nc
    elapsed = time.perf_counter() - t0

    def combine(key: str, se_key: str) -> tuple[float, float]:
        total_n = sum(nc for nc, _ in chunks)
        mean = sum(nc * ev[key] for nc, ev in chunks) / total_n
        ss = 0.0
        for nc, ev in chunks:
            s2 = nc * (ev[se_key] ** 2)
            ss += (nc - 1) * s2 + nc * ((ev[key] - mean) ** 2)
        se = math.sqrt((ss / (total_n - 1)) / total_n)
        return mean, se

    spce, spce_se = combine("spce", "spce_se")
    snmc, snmc_se = combine("snmc", "snmc_se")
    return {
        "spce": spce,
        "spce_se": spce_se,
        "snmc": snmc,
        "snmc_se": snmc_se,
        "L": L,
        "n_eval": n_eval,
        "chunk": chunk,
        "dtype": "float64",
        "eval_seconds": elapsed,
    }


def summarize_curve(history: torch.Tensor) -> dict[str, float | list[dict[str, float | int]]]:
    n = history.numel()
    checkpoints = sorted({1, n, *range(100, n + 1, 100)})
    pts = [{"step": s, "spce_train": float(history[s - 1])} for s in checkpoints]
    tail = min(100, n)
    return {
        "first": float(history[0]),
        "last": float(history[-1]),
        "last_100_mean": float(history[-tail:].mean()),
        "max": float(history.max()),
        "checkpoints": pts,
    }


def save_stage(directory, stage, policy, optimizer, generator):
    buffer = io.BytesIO()
    torch.save({"policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                "generator": generator.get_state(), "step": stage}, buffer)
    raw = buffer.getvalue()
    if len(raw) > 50_000_000:
        raise ValueError(f"stage checkpoint exceeds 50 MB: {len(raw)} bytes")
    digest = hashlib.sha256(raw).hexdigest()
    (directory / f"stage{stage}.pt").write_bytes(raw)
    (directory / f"stage{stage}.sha256").write_text(digest + "\n", encoding="ascii")
    (directory / f"stage{stage}.json").write_text(
        json.dumps({"sha256": digest, "b64": base64.b64encode(raw).decode("ascii")}),
        encoding="ascii",
    )
    return len(raw)


def load_stage(directory, stage, device):
    raw = (directory / f"stage{stage}.pt").read_bytes()
    expected = (directory / f"stage{stage}.sha256").read_text(encoding="ascii").strip()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"stage {stage} checkpoint hash mismatch")
    state = torch.load(io.BytesIO(raw), map_location=device, weights_only=True)
    if state["step"] != stage:
        raise ValueError(f"stage {stage} checkpoint contains step {state['step']}")
    return state


def run_stage(
    stage_idx: int,
    stage_steps: list[int],
    args: argparse.Namespace,
    device: torch.device,
    train_dtype: torch.dtype,
    ckpt_dir: pathlib.Path,
) -> dict[str, float | int]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    offset = sum(stage_steps[:stage_idx])
    steps = stage_steps[stage_idx]

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)

    policy = DADLocationPolicy(hidden_dim=256, encoding_dim=16).to(device=device, dtype=train_dtype)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    if stage_idx > 0:
        state = load_stage(ckpt_dir, stage_idx, device)
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
    stage_lr = optimizer.param_groups[0]["lr"]

    prior_sample, simulate, log_likelihood = make_model(device, train_dtype)
    train_gen = torch.Generator(device=device).manual_seed(args.seed + 1 + stage_idx)

    t0 = time.perf_counter()
    train_out = spce_policy_design(
        policy, simulate, log_likelihood, prior_sample,
        T=args.T, L=args.L_train, n=args.n_train, steps=steps, optimizer=optimizer,
        lr_gamma=args.lr_gamma,
        lr_decay_every=args.lr_decay_every,
        n_eval=2, generator=train_gen,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    hist = train_out["history"].detach().cpu()
    checkpoint_bytes = save_stage(ckpt_dir, stage_idx + 1, policy, optimizer, train_gen)
    meta = {
        "stage": stage_idx,
        "checkpoint_bytes": checkpoint_bytes,
        "offset": offset,
        "steps": steps,
        "lr_start": stage_lr,
        "train_seed": args.seed + 1 + stage_idx,
        "seconds": elapsed,
        "ms_per_step": 1000.0 * elapsed / steps,
        "peak_gpu_mb": peak_mem_mb,
        "first": float(hist[0]),
        "last": float(hist[-1]),
        "max": float(hist.max()),
    }
    (ckpt_dir / f"stage_{stage_idx}_meta.json").write_text(json.dumps(dict(meta, history=hist.tolist()), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    return meta


def run_eval(
    stage_steps: list[int],
    args: argparse.Namespace,
    device: torch.device,
    ckpt_dir: pathlib.Path,
) -> dict:
    last_idx = len(stage_steps) - 1
    policy = DADLocationPolicy(hidden_dim=256, encoding_dim=16).to(device=device, dtype=torch.float64)
    state = load_stage(ckpt_dir, last_idx + 1, device)
    policy.load_state_dict({k: v.to(device=device, dtype=torch.float64) for k, v in state["policy"].items()})
    policy.eval()

    stage_metas = [json.loads((ckpt_dir / f"stage_{i}_meta.json").read_text(encoding="utf-8")) for i in range(len(stage_steps))]
    full_history = torch.tensor([value for meta in stage_metas for value in meta.pop("history")], dtype=torch.float64)
    total_steps = int(full_history.numel())
    total_train_seconds = sum(float(m["seconds"]) for m in stage_metas)
    peak_mem_mb = max(float(m["peak_gpu_mb"]) for m in stage_metas)

    dad_eval = eval_policy_chunked(
        policy, T=args.T, L=args.L_eval, n_eval=args.n_eval,
        chunk=args.eval_chunk, device=device, seed=args.seed + 100,
    )
    rand_eval = eval_policy_chunked(
        RandomPolicy(torch.Generator(device=device).manual_seed(args.seed + 201)),
        T=args.T, L=args.L_eval, n_eval=args.n_eval,
        chunk=args.eval_chunk, device=device, seed=args.seed + 200,
    )
    grid_eval = eval_policy_chunked(
        FixedGridPolicy(args.T).to(device=device),
        T=args.T, L=args.L_eval, n_eval=args.n_eval,
        chunk=args.eval_chunk, device=device, seed=args.seed + 300,
    )

    diff = abs(dad_eval["spce"] - PUBLISHED["dad_spce"])
    tol = 2.0 * math.sqrt(dad_eval["spce_se"] ** 2 + PUBLISHED["dad_spce_se"] ** 2)
    verdict = "MATCH" if diff <= tol else "NO MATCH"

    result = {
        "issue": 1625,
        "config": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "T": args.T,
            "L_train": args.L_train,
            "n_train": args.n_train,
            "steps": total_steps,
            "stage_steps": stage_steps,
            "lr": args.lr,
            "betas": [args.beta1, args.beta2],
            "lr_gamma": args.lr_gamma,
            "lr_decay_every": args.lr_decay_every,
            "train_dtype": args.train_dtype,
            "L_eval": args.L_eval,
            "n_eval": args.n_eval,
            "eval_chunk": args.eval_chunk,
            "seed": args.seed,
            "train_stage_seeds": [args.seed + 1 + i for i in range(len(stage_steps))],
            "eval_seeds": {"dad": args.seed + 100, "random": args.seed + 200, "fixed_grid": args.seed + 300},
            "architecture": {
                "encoder": "Linear(3, 256) -> ReLU -> Linear(256, 16)",
                "pooling": "sum over history pairs (0 when t=0)",
                "emitter": "Linear(16, 2)",
            },
            "optimizer_note": (
                "Three consecutive spce_policy_design calls (16k, 16k, 18k) on the same policy with "
                "Adam(betas=(0.8, 0.998)), lr_gamma=0.98 every 1000 steps, and continuous stage base "
                "lr = 5e-5 * 0.98^(offset/1000). "
                "Policy and Adam moments are restored at the two stage boundaries."
            ),
        },
        "training": {
            "seconds": total_train_seconds,
            "ms_per_step": 1000.0 * total_train_seconds / total_steps,
            "peak_gpu_mb": peak_mem_mb,
            "stages": stage_metas,
            "curve": summarize_curve(full_history),
            "history_every_100": [float(full_history[i]) for i in range(0, total_steps, 100)],
        },
        "eval": {
            "dad": dad_eval,
            "random": rand_eval,
            "fixed_grid": grid_eval,
        },
        "published": PUBLISHED,
        "comparison": {
            "abs_diff_spce": diff,
            "two_sigma_tol": tol,
            "verdict": verdict,
        },
    }

    payload = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="DAD location finding benchmark run 3 (#1625)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--T", type=int, default=30)
    p.add_argument("--L-train", type=int, default=2000)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--stage-steps", type=int, nargs="+", default=[16_000, 16_000, 18_000])
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta1", type=float, default=0.8)
    p.add_argument("--beta2", type=float, default=0.998)
    p.add_argument("--lr-gamma", type=float, default=0.98)
    p.add_argument("--lr-decay-every", type=int, default=1000)
    p.add_argument("--L-eval", type=int, default=500_000)
    p.add_argument("--n-eval", type=int, default=2048)
    p.add_argument("--eval-chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--ckpt-dir", type=pathlib.Path, default=pathlib.Path("dad_ckpt"))
    p.add_argument("--stage", choices=("0", "1", "2", "eval", "all"), default="all")
    p.add_argument("--out", type=pathlib.Path, default=None)
    args = p.parse_args()

    device = torch.device(args.device)
    train_dtype = torch.float32 if args.train_dtype == "float32" else torch.float64

    if args.stage == "all":
        for i in range(len(args.stage_steps)):
            run_stage(i, args.stage_steps, args, device, train_dtype, args.ckpt_dir)
        run_eval(args.stage_steps, args, device, args.ckpt_dir)
    elif args.stage == "eval":
        run_eval(args.stage_steps, args, device, args.ckpt_dir)
    else:
        run_stage(int(args.stage), args.stage_steps, args, device, train_dtype, args.ckpt_dir)


if __name__ == "__main__":
    main()
