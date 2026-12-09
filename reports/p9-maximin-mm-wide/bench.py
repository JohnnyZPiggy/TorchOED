"""P9 CPU benchmark: wide Michaelis-Menten maximin D-design (#1320)."""
from __future__ import annotations
import json, math, os, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed import maximin_certificate, maximin_design
from torchoed.certificates.screening import screen_maximin

R_STAR = 0.8392481081545345
CALL_CAP, TOTAL_CAP = 60.0, 1500.0
OUT_DIR = Path(__file__).resolve().parent


def make_F(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.arange(1, n + 1, dtype=torch.float64) / n
    b = torch.tensor([0.1, 1.0], dtype=torch.float64)
    denom = b[:, None] + x[None, :]
    f1 = x[None, :] / denom
    f2 = -f1 / denom
    F = torch.stack([f1, f2], dim=-1)
    c_b = -(math.log(64.0) + 2.0 * b.log() + 6.0 * (b + 1.0).log())
    return x, F, -0.5 * c_b


def eval_R(x: torch.Tensor, w: torch.Tensor) -> float:
    nz = w > 0
    xn, wn = x[nz], w[nz]
    b_all = torch.linspace(0.1, 1.0, 10_000, dtype=torch.float64)
    rmin = float("inf")
    for b in b_all.split(1000):
        d = b[:, None] + xn[None, :]
        f1 = xn[None, :] / d
        f2 = -f1 / d
        m11 = (f1 * f1 * wn).sum(1)
        m12 = (f1 * f2 * wn).sum(1)
        m22 = (f2 * f2 * wn).sum(1)
        det = (m11 * m22 - m12 * m12).clamp(min=1e-300)
        cb = -(math.log(64.0) + 2.0 * b.log() + 6.0 * (b + 1.0).log())
        rmin = min(rmin, float(torch.exp(0.5 * (det.log() - cb)).min().item()))
    return rmin


def cluster_support(x: torch.Tensor, w: torch.Tensor) -> list[dict[str, float]]:
    idx = torch.nonzero(w > 1e-4, as_tuple=False).flatten().tolist()
    if not idx:
        return []
    clusters, cur = [], [idx[0]]
    for i in idx[1:]:
        if float(x[i] - x[cur[-1]]) <= 0.01:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)
    out = []
    for c in clusters:
        wc = w[c]
        mass = float(wc.sum().item())
        loc = float((wc * x[c]).sum().item() / mass)
        out.append({"location": round(loc, 8), "mass": round(mass, 8)})
    return out


def run_worker(n: int, mode: str, delta: float, max_iter: int) -> dict:
    torch.set_num_threads(1)
    x, F, c_scr = make_F(n)
    t0 = time.perf_counter()
    try:
        if mode == "screened_fw":
            warm = maximin_design(F, "D", method="frank_wolfe", tol=1e-7, max_iter=1000)
            drop = screen_maximin(F, warm["weights"], c=c_scr)
            keep = ~drop
            n_surv = int(keep.sum().item())
            res = maximin_design(F[:, keep, :], "D", method="frank_wolfe", tol=1e-7, max_iter=max_iter)
            w = torch.zeros(n, dtype=torch.float64)
            w[keep] = res["weights"]
        else:
            kw = {"method": mode, "tol": 1e-7, "max_iter": max_iter}
            if mode == "mirror_prox":
                kw["delta"] = delta
            res = maximin_design(F, "D", **kw)
            w, n_surv = res["weights"], n
        wall = time.perf_counter() - t0
    except Exception as exc:
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "wall_seconds": round(time.perf_counter() - t0, 4)}
    c_lam = maximin_certificate(F, w, "D", lam=res["lam"])
    c_uni = maximin_certificate(F, w, "D")
    return {
        "status": "PASS",
        "iterations": int(res["iterations"]),
        "reason": str(res["reason"]),
        "wall_seconds": round(wall, 4),
        "ratio_bound": float(res["ratio_bound"]),
        "cert_ratio_bound_lam": float(c_lam["ratio_bound"]),
        "cert_ratio_bound_uniform": float(c_uni["ratio_bound"]),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "R": eval_R(x, w),
        "n_surviving": n_surv,
        "support_clusters": cluster_support(x, w),
    }


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        out = run_worker(int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5]))
        print(json.dumps(out))
        return
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    torch.set_num_threads(1)
    t_start = time.perf_counter()
    rows = []
    plan = [
        ("frank_wolfe", 0.0, [1000, 10_000]),
        ("mirror_prox", 0.1, [1000, 10_000]),
        ("mirror_prox", 0.01, [1000, 10_000]),
        ("mirror_prox", 0.5, [1000, 10_000]),
        ("screened_fw", 0.0, [10_000]),
    ]
    for n in [100, 400, 1000, 4000]:
        for mode, delta, iters in plan:
            capped = False
            for mi in iters:
                base = {"n": n, "method": mode, "delta": delta if mode == "mirror_prox" else None, "max_iter": mi}
                if time.perf_counter() - t_start >= TOTAL_CAP:
                    rows.append({**base, "status": "NOT_RUN", "reason": "total_cap_25m"})
                    continue
                if capped:
                    rows.append({**base, "status": "NOT_RUN", "reason": "prev_call_cap_60s"})
                    continue
                rem = min(CALL_CAP, max(1.0, TOTAL_CAP - (time.perf_counter() - t_start)))
                t_c = time.perf_counter()
                try:
                    proc = subprocess.run(
                        [sys.executable, __file__, "--worker", str(n), mode, str(delta), str(mi)],
                        capture_output=True, text=True, timeout=rem, env=env, check=True,
                    )
                    res = json.loads(proc.stdout.strip().splitlines()[-1])
                except subprocess.TimeoutExpired:
                    res = {"status": "TIMEOUT", "reason": "call_cap_60s", "wall_seconds": round(time.perf_counter() - t_c, 4)}
                    capped = True
                except subprocess.CalledProcessError as e:
                    res = {"status": "ERROR", "error": (e.stderr or e.stdout).strip()[-300:], "wall_seconds": round(time.perf_counter() - t_c, 4)}
                    capped = True
                rows.append({**base, **res})
                print(f"n={n} {mode} d={delta} it={mi}: {res['status']} wall={res.get('wall_seconds')} R={res.get('R')}", flush=True)
    meta = {
        "cpu": platform.processor(), "python": platform.python_version(),
        "torch": torch.__version__, "num_threads": torch.get_num_threads(),
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "R_star_theta": R_STAR, "rows": rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
