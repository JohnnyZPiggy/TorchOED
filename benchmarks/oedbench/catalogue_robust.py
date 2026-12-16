"""Robust D-maximin OEDBench catalogue over parameter boxes (#1918)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util, json, math, platform, subprocess, sys, time
from pathlib import Path

import torch
from torchoed import approximate_design, box_hessian_bounds
from torchoed.robust import box_maximin_design

REPO, OUT, DT = Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[2] / "reports" / "i1-catalogue-robust", torch.float64


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm_features(kind: str, x: torch.Tensor, p_val: torch.Tensor) -> torch.Tensor:
    if kind == "mm":
        s = x / (x + torch.exp(p_val))
        return torch.stack((s, -s * (1.0 - s)), dim=1)
    z = x * torch.exp(p_val)
    ez = torch.exp(-z)
    return torch.stack((ez, -z * ez), dim=1)


def _rescore_logistic(x: torch.Tensor, w: torch.Tensor, lo: list[float], hi: list[float]) -> float:
    aa, bb = torch.meshgrid(torch.linspace(lo[0], hi[0], 200, dtype=DT), torch.linspace(lo[1], hi[1], 200, dtype=DT), indexing="ij")
    th, (i, j) = torch.stack((aa.reshape(-1), bb.reshape(-1)), dim=1), torch.triu_indices(len(x), len(x), offset=1)
    dx2, effs = (x[j] - x[i]).square(), []
    for c in th.split(1000):
        p = torch.sigmoid(c[:, :1] + c[:, 1:] * x[None, :])
        wt = p * (1.0 - p)
        s0, s1, s2 = (wt * w).sum(1), (wt * (w * x)).sum(1), (wt * (w * x * x)).sum(1)
        effs.append(((s0 * s2 - s1 * s1).clamp_min(0.0) / (0.25 * wt[:, i] * wt[:, j] * dx2[None, :]).max(dim=1).values).sqrt())
    eff = torch.cat(effs)
    worst = float(eff.min())
    for idx in eff.topk(20, largest=False).indices.tolist():
        p = torch.sigmoid(th[idx, 0] + th[idx, 1] * x)
        sw = (p * (1.0 - p)).sqrt()
        F = torch.stack((sw, sw * x), dim=1)
        r = approximate_design(F, "D", tol=1e-10)
        d_opt, d_w = float(torch.linalg.det((F * r["weights"][:, None]).T @ F)), float(torch.linalg.det((F * w[:, None]).T @ F))
        worst = min(worst, math.sqrt(max(0.0, d_w) / d_opt))
    return worst


def _rescore_emax(x: torch.Tensor, w: torch.Tensor, lo: float, hi: float) -> float:
    effs = []
    for e_c in torch.linspace(lo, hi, 20_000, dtype=DT).split(1000):
        s = x[None, :] / (e_c[:, None] + x[None, :])
        F = torch.stack((torch.ones_like(s), s, -s / (e_c[:, None] + x[None, :])), dim=-1)
        det_w = torch.linalg.det(torch.einsum("bmi,m,bmj->bij", F, w, F)).clamp_min(0.0)
        d3 = (s[:, 1:-1] * (-s[:, -1:] / (e_c[:, None] + 1.0)) - s[:, -1:] * (-s[:, 1:-1] / (e_c[:, None] + x[None, 1:-1]))).square() / 27.0
        effs.append((det_w / d3.max(dim=1).values).pow(1.0 / 3.0))
    return float(torch.cat(effs).min())


def _entries() -> list[tuple]:
    interior, mm, exp = _load("reports/p9-box-interior/run.py", "p9_interior"), _load("reports/p9-mm-maximin-exit/bench.py", "mm_bench"), _load("reports/p9-expdecay-maximin-exit/bench.py", "exp_bench")
    specs = []
    for idx in range(3):
        lo_v, hi_v, pts, _, atoms, _, ref = mm.CASES[idx]
        x = torch.cat((torch.arange(1, 201, dtype=DT) / 200, torch.tensor(pts, dtype=DT))).unique()
        specs.append((f"mm-{lo_v:g}-{hi_v:g}", "michaelis_menten_log", "log", [lo_v, hi_v], f"1/200 + pts ({len(x)})",
                      x, torch.tensor([1.0, math.log(lo_v)], dtype=DT), torch.tensor([1.0, math.log(hi_v)], dtype=DT),
                      lambda th, x=x: _norm_features("mm", x, th[1]),
                      lambda w, x=x, lo_v=lo_v, hi_v=hi_v, atoms=atoms: interior._rescore(mm.features, x, w, mm.grid(lo_v, hi_v, atoms, 20_000), interior._mm_local)[0], ref))
    for idx in range(3):
        lo_v, hi_v, pts, _, atoms, _, ref = exp.CASES[idx][:7]
        x = torch.cat((torch.arange(1001, dtype=DT) / 1000, torch.tensor(pts, dtype=DT))).unique()
        specs.append((f"exp-{lo_v:g}-{hi_v:g}", "exp_decay_log", "log", [lo_v, hi_v], f"1/1000 + pts ({len(x)})",
                      x, torch.tensor([1.0, math.log(lo_v)], dtype=DT), torch.tensor([1.0, math.log(hi_v)], dtype=DT),
                      lambda th, x=x: _norm_features("exp", x, th[1]),
                      lambda w, x=x, lo_v=lo_v, hi_v=hi_v, atoms=atoms: interior._rescore(exp.features, x, w, exp.grid(lo_v, hi_v, atoms, 20_000), interior._exp_local)[0], ref))
    x_l = torch.linspace(-1.0, 1.0, 101, dtype=DT)
    f_log = lambda th: (lambda sw: torch.stack((sw, sw * x_l), dim=1))((torch.sigmoid(th[0] + th[1] * x_l) * (1.0 - torch.sigmoid(th[0] + th[1] * x_l))).sqrt())
    for eid, lo_b, hi_b in (("logistic-0_1-0_3", [0.0, 0.0], [1.0, 3.0]), ("logistic-m0.5_0.5-2_3", [-0.5, 2.0], [0.5, 3.0])):
        specs.append((eid, "logistic", "direct", [lo_b, hi_b], "[-1, 1] step 0.02 (101)", x_l, torch.tensor(lo_b, dtype=DT), torch.tensor(hi_b, dtype=DT), f_log,
                      lambda w, lo_b=lo_b, hi_b=hi_b: _rescore_logistic(x_l, w, lo_b, hi_b), None))
    x_e = torch.linspace(0.0, 1.0, 101, dtype=DT)
    f_emax = lambda th: (lambda s: torch.stack((torch.ones_like(x_e), s, -th[1] * s / (th[2] + x_e)), dim=1))(x_e / (th[2] + x_e))
    for eid, lo_v, hi_v in (("emax-0.1-0.5", 0.1, 0.5), ("emax-0.2-1", 0.2, 1.0)):
        specs.append((eid, "emax", "direct", [lo_v, hi_v], "[0, 1] step 0.01 (101)", x_e, torch.tensor([0.0, 1.0, lo_v], dtype=DT), torch.tensor([0.0, 1.0, hi_v], dtype=DT), f_emax,
                      lambda w, lo_v=lo_v, hi_v=hi_v: _rescore_emax(x_e, w, lo_v, hi_v), None))
    return specs


def _run_one(idx: int) -> dict:
    torch.set_num_threads(1)
    eid, model, mode, box, grid_desc, x, lo_t, hi_t, f_fn, rescore_fn, pub = _entries()[idx]
    t0 = time.perf_counter()
    r = box_maximin_design(
        f_fn, lambda l, h: box_hessian_bounds(model, x, l, h), lo_t, hi_t, eps=0.005, tol=1e-6,
        max_boxes=16384, master="interior", whiten=True,
        metric_hessian_bounds=lambda l, h, c: box_hessian_bounds(model, x, l, h, metric=c),
    )
    sec, w = time.perf_counter() - t0, r["weights"]
    mask = w > 1e-6
    return {
        "id": eid, "model": model.removesuffix("_log"), "mode": mode, "box": box, "candidate_grid": grid_desc,
        "lower_exp": math.exp(float(r["lower"])), "upper_exp": math.exp(float(r["upper"])),
        "boxes": int(r["boxes"]), "rounds": int(r["rounds"]), "seconds": sec, "reason": str(r["reason"]),
        "support": x[mask].tolist(), "weights_support": (w[mask] / w[mask].sum()).tolist(), "weights": w.tolist(),
        "rescore": rescore_fn(w), "published": pub,
    }


def _spawn(idx: int) -> dict:
    t0 = time.monotonic()
    try:
        row = json.loads(subprocess.run([sys.executable, str(Path(__file__).resolve()), str(idx)], capture_output=True, text=True, check=True, timeout=600).stdout)
        print(f"{row['id']:22s} ({row['mode']:6s}) [{row['lower_exp']:.6f}, {row['upper_exp']:.6f}] boxes={row['boxes']:4d} rounds={row['rounds']:2d} sec={row['seconds']:6.2f} rescore={row['rescore']:.6f} {row['reason']}", flush=True)
        return row
    except subprocess.TimeoutExpired:
        eid, model, mode, box, grid_desc, *_, pub = _entries()[idx]
        row = {"id": eid, "model": model.removesuffix("_log"), "mode": mode, "box": box, "candidate_grid": grid_desc,
               "lower_exp": None, "upper_exp": None, "boxes": None, "rounds": None, "seconds": time.monotonic() - t0,
               "reason": "timeout_600s", "support": [], "weights_support": [], "weights": [], "rescore": None, "published": pub}
        print(f"{eid:22s} TIMEOUT ({row['seconds']:.2f}s)", flush=True)
        return row


def main() -> None:
    with ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(_spawn, range(10)))
    sha = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO, text=True).strip()
    env = {"source": sha, "cpu": platform.processor(), "python": platform.python_version(), "torch": torch.__version__, "threads": 1}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "catalogue.json").write_text(json.dumps({"environment": env, "entries": rows}, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# OEDBench robust D-maximin catalogue over parameter boxes (#1918)", "", f"Environment: `{env}`",
        "Command: `.venv\\Scripts\\python.exe benchmarks/oedbench/catalogue_robust.py` (`eps=0.005`, `tol=1e-6`, `max_boxes=16384`, `master=\"interior\"`, `whiten=True`, metric bounds, `log` mode for MM/Exp, 600 s/row)", "",
        "| id | model | mode | box | grid | [exp(L), exp(U)] | rescore | published | boxes | rounds | support | sec | reason |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        pub = f"{r['published']:.6f}" if r["published"] is not None else "—"
        if r["lower_exp"] is not None:
            lines.append(f"| {r['id']} | {r['model']} | {r['mode']} | {r['box']} | {r['candidate_grid']} | [{r['lower_exp']:.6f}, {r['upper_exp']:.6f}] | {r['rescore']:.6f} | {pub} | {r['boxes']} | {r['rounds']} | {len(r['support'])} | {r['seconds']:.2f} | {r['reason']} |")
        else:
            lines.append(f"| {r['id']} | {r['model']} | {r['mode']} | {r['box']} | {r['candidate_grid']} | — | — | {pub} | — | — | — | {r['seconds']:.2f} | {r['reason']} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(_run_one(int(sys.argv[1])), allow_nan=False)) if len(sys.argv) == 2 else main()
