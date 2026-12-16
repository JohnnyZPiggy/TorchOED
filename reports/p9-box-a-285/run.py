"""P9 / I1 A-maximin boxes with §285 vs §215 (#2010)."""
from __future__ import annotations

import json, math, os, platform, subprocess, sys, time
from pathlib import Path
import torch

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from torchoed.approximate import approximate_design
from torchoed.certificates.robust import box_a_bound
from torchoed.robust import box_maximin_design

ROOT, DT = Path(__file__).resolve().parent, torch.float64
X = torch.arange(1, 401, dtype=DT) / 400.0
SEARCH_BOXES = [("k=1", 0.55 - 0.45 / 2, 0.55 + 0.45 / 2), ("k=2", 0.55 - 0.45 / 4, 0.55 + 0.45 / 4),
                ("k=4", 0.55 - 0.45 / 16, 0.55 + 0.45 / 16), ("k=6", 0.55 - 0.45 / 64, 0.55 + 0.45 / 64),
                ("[1,2]", 1.0, 2.0)]


def _mm_f(b: float | torch.Tensor) -> torch.Tensor:
    bx = b + X
    return torch.stack([X / bx, -X / (bx * bx)], dim=-1)

def _mm_fj(b: float) -> tuple[torch.Tensor, torch.Tensor]:
    bx = b + X
    return _mm_f(b), torch.stack([-X / (bx * bx), 2.0 * X / (bx**3)], dim=-1).unsqueeze(-1)

def _mm_hess(b_lo: float | torch.Tensor) -> torch.Tensor:
    bx = b_lo + X
    return torch.hypot(2.0 * X / (bx**3), 6.0 * X / (bx**4))


def _bound_table() -> dict:
    b0 = 0.55
    F0, J0 = _mm_fj(b0)
    w = torch.zeros_like(X)
    w[[54, 102, 399]] = 1.0 / 3.0
    rows = []
    for k in range(1, 11):
        r = 0.45 / (2**k)
        H = _mm_hess(b0 - r)
        hw = torch.tensor([r], dtype=DT)
        r215 = box_a_bound(F0, J0, H, w, hw, second_order=False)
        r285_opt = box_a_bound(F0, J0, H, w, hw, second_order=True)
        r285_w = box_a_bound(F0, J0, H, w, hw, reference_weights=w, second_order=True)
        grid = torch.linspace(b0 - r, b0 + r, 20_001, dtype=DT)
        true_inf, prev_w = float("inf"), None
        for b in grid.tolist():
            Fb = _mm_f(b)
            phi_w = torch.linalg.inv(Fb.T @ (w[:, None] * Fb)).trace().item()
            opt = approximate_design(Fb, "A", tol=1e-12, initial_weights=prev_w)
            prev_w = opt["weights"]
            true_inf = min(true_inf, math.log(-float(opt["value"]) / phi_w))
        rows.append(dict(k=k, R=r, l_215=r215["l_a"], l_285_opt=r285_opt["l_a_second_order"],
                         l_285_w=r285_w["l_a_second_order"], true_inf=true_inf))

    def _slope(key: str) -> float:
        sub = [row for row in rows if row["k"] >= 6 and math.isfinite(row[key]) and row["true_inf"] > row[key]]
        xs = torch.tensor([math.log(row["R"]) for row in sub], dtype=DT)
        ys = torch.tensor([math.log(row["true_inf"] - row[key]) for row in sub], dtype=DT)
        return float(((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum())

    return dict(rows=rows, slope_k6_10_opt=_slope("l_285_opt"), slope_k6_10_w=_slope("l_285_w"))


def _worker(lo_v: float, hi_v: float, whiten: bool) -> dict:
    t0 = time.perf_counter()
    res = box_maximin_design(
        lambda th: _mm_f(th[0]), lambda lo, _hi: _mm_hess(lo[0]),
        torch.tensor([lo_v], dtype=DT), torch.tensor([hi_v], dtype=DT),
        criterion="A", master="interior", eps=0.005, tol=1e-6, max_boxes=16384, whiten=whiten,
    )
    dt = time.perf_counter() - t0
    L, U = float(res["lower"]), float(res["upper"])
    return dict(lower=L, upper=U, exp_L=math.exp(L) if math.isfinite(L) else 0.0,
                exp_U=math.exp(U) if math.isfinite(U) else float("inf"),
                boxes=int(res["boxes"]), rounds=int(res["rounds"]),
                reason=str(res["reason"]), seconds=round(dt, 3))


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4] == "1")))
        return
    t0 = time.perf_counter()
    bt = _bound_table()
    search_rows = []
    for label, lo_v, hi_v in SEARCH_BOXES:
        for method, whiten in (("§215", False), ("§285", True)):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(lo_v), str(hi_v), "1" if whiten else "0"]
            t1 = time.perf_counter()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=True)
                rec = json.loads(p.stdout.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                rec = dict(lower=None, upper=None, exp_L=None, exp_U=None, boxes=None, rounds=None,
                           reason="timeout_600s", seconds=round(time.perf_counter() - t1, 3))
            except subprocess.CalledProcessError as exc:
                err = (exc.stderr or exc.stdout or "").strip().splitlines()
                rec = dict(lower=None, upper=None, exp_L=None, exp_U=None, boxes=None, rounds=None,
                           reason=f"FAIL: {err[-1] if err else exc.returncode}", seconds=round(time.perf_counter() - t1, 3))
            rec.update(box=label, lo=lo_v, hi=hi_v, method=method)
            search_rows.append(rec)
            print(f"{label:6s} {method}: reason={rec['reason']} boxes={rec['boxes']} s={rec['seconds']}", flush=True)
    out = dict(cpu=platform.processor() or platform.machine(), python=platform.python_version(),
               torch=torch.__version__, threads=1,
               library_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               command=" ".join(sys.argv), wall_s=round(time.perf_counter() - t0, 3),
               bound_table=bt, search=search_rows)
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
