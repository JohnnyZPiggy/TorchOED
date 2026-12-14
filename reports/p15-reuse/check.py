"""Bounded package metadata, install, and exact D-A Pareto-front probes for P15 entry (#1781)."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch

MAIN = "bfd5bf64597e6cecfd411ce8f832424106caced8"
PYPI_PACKAGES = ("pymoo", "platypus-opt", "paretoset", "desdeo")
CRAN_PACKAGES = ("ICAOD", "OptimalDesign", "acebayes")
W_LO = 1e-6
W_HI = 0.5 - 1e-6


def _info_matrix(w: torch.Tensor) -> torch.Tensor:
    two_w = 2.0 * w
    zeros = torch.zeros_like(w)
    ones = torch.ones_like(w)
    r0 = torch.stack((ones, zeros, two_w), dim=-1)
    r1 = torch.stack((zeros, two_w, zeros), dim=-1)
    r2 = torch.stack((two_w, zeros, two_w), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def _a_trace(w: torch.Tensor) -> torch.Tensor:
    M = _info_matrix(w)
    return torch.linalg.inv(M).diagonal(dim1=-2, dim2=-1).sum(dim=-1)


def _d_det(w: torch.Tensor) -> torch.Tensor:
    return torch.linalg.det(_info_matrix(w))


def _golden_section_min(fn, a: float, b: float, tol: float = 1e-14) -> tuple[float, float]:
    phi = (5.0**0.5 - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = fn(c)
    fd = fn(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = fn(d)
    w_star = 0.5 * (a + b)
    return w_star, fn(w_star)


def pareto_filter_max_2d(pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (indices, non-dominated points) for 2D maximisation, sorted by increasing x0."""
    order = torch.argsort(pts[:, 0], descending=True, stable=True)
    sorted_pts = pts[order]
    # Keep point i iff its y strictly exceeds all strictly-higher-x points,
    # or ties in x with the maximum y (filter exact duplicates to unique front points).
    keep_mask = torch.zeros(len(sorted_pts), dtype=torch.bool)
    best_y = -float("inf")
    prev_x = float("inf")
    for i in range(len(sorted_pts)):
        x = float(sorted_pts[i, 0])
        y = float(sorted_pts[i, 1])
        if y > best_y:
            keep_mask[i] = True
            best_y = y
            prev_x = x
        elif x == prev_x and y == best_y:
            continue
    kept = order[keep_mask]
    # Sort by increasing eff_D
    kept = kept.flip(0)
    return kept, pts[kept]


def hypervolume_2d(front: torch.Tensor) -> float:
    """Exact 2D hypervolume w.r.t. reference (0, 0) for maximisation front sorted by x0."""
    if front.numel() == 0:
        return 0.0
    order = torch.argsort(front[:, 0], stable=True)
    f = front[order]
    x = f[:, 0].clamp_min(0.0)
    y = f[:, 1].clamp_min(0.0)
    dx = torch.cat((x[:1], x[1:] - x[:-1]))
    return float((dx * y).sum())


def oracle_context() -> dict[str, float]:
    w_d = 1.0 / 3.0
    det_d = float(_d_det(torch.tensor(w_d, dtype=torch.float64)))

    grid_a = torch.linspace(W_LO, W_HI, 1_000_000, dtype=torch.float64)
    tr_grid = _a_trace(grid_a)
    idx_min = int(torch.argmin(tr_grid))
    w_a_grid = float(grid_a[idx_min])
    tr_a_grid = float(tr_grid[idx_min])

    lo = float(grid_a[max(0, idx_min - 1)])
    hi = float(grid_a[min(len(grid_a) - 1, idx_min + 1)])
    w_a_gs, tr_a_gs = _golden_section_min(
        lambda x: float(_a_trace(torch.tensor(x, dtype=torch.float64))), lo, hi, tol=1e-14
    )
    return dict(
        w_d=w_d,
        det_d=det_d,
        w_a_grid=w_a_grid,
        tr_a_grid=tr_a_grid,
        w_a_gs=w_a_gs,
        tr_a_gs=tr_a_gs,
    )


def efficiencies(w: torch.Tensor, ctx: dict[str, float]) -> torch.Tensor:
    eff_d = (_d_det(w) / ctx["det_d"]).clamp_min(0.0) ** (1.0 / 3.0)
    eff_a = ctx["tr_a_gs"] / _a_trace(w)
    return torch.stack((eff_d, eff_a), dim=-1)


def run_oracle() -> dict:
    tick = time.perf_counter()
    ctx = oracle_context()
    w_grid = torch.linspace(W_LO, W_HI, 100_000, dtype=torch.float64)
    pts = efficiencies(w_grid, ctx)
    kept, front = pareto_filter_max_2d(pts)
    w_front = w_grid[kept]
    hv = hypervolume_2d(front)
    return dict(
        **ctx,
        n_front=int(len(front)),
        w_min=float(w_front.min()),
        w_max=float(w_front.max()),
        endpoint_a=dict(w=float(w_front[0]), eff_D=float(front[0, 0]), eff_A=float(front[0, 1])),
        endpoint_d=dict(w=float(w_front[-1]), eff_D=float(front[-1, 0]), eff_A=float(front[-1, 1])),
        hypervolume=hv,
        seconds=time.perf_counter() - tick,
    )


def run_candidate_smoke(name: str, oracle_hv: float, ctx: dict[str, float]) -> dict:
    if name == "pymoo":
        import numpy as np
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class QuadDA(Problem):
            def __init__(self):
                super().__init__(n_var=1, n_obj=2, xl=np.array([W_LO]), xu=np.array([W_HI]))

            def _evaluate(self, X, out, *args, **kwargs):
                w = torch.as_tensor(X[:, 0], dtype=torch.float64)
                eff = efficiencies(w, ctx).numpy()
                out["F"] = -eff

        tick = time.perf_counter()
        res = minimize(QuadDA(), NSGA2(pop_size=40), ("n_gen", 100), seed=0, verbose=False)
        elapsed = time.perf_counter() - tick
        pts = torch.as_tensor(-res.F, dtype=torch.float64)
        _, front = pareto_filter_max_2d(pts)
        hv = hypervolume_2d(front)
        return dict(
            algorithm="NSGA2(pop_size=40, n_gen=100, seed=0)",
            n_nondominated=int(len(front)),
            hypervolume=hv,
            hv_gap=oracle_hv - hv,
            seconds=elapsed,
        )

    if name == "platypus-opt":
        import random
        from platypus import NSGAII, Problem, Real

        random.seed(0)
        problem = Problem(1, 2)
        problem.types[:] = Real(W_LO, W_HI)
        problem.directions[:] = Problem.MAXIMIZE

        def evaluate(vars_):
            w = torch.tensor([float(vars_[0])], dtype=torch.float64)
            eff = efficiencies(w, ctx)[0]
            return [float(eff[0]), float(eff[1])]

        problem.function = evaluate
        tick = time.perf_counter()
        algo = NSGAII(problem, population_size=40)
        algo.run(40 * 100)
        elapsed = time.perf_counter() - tick
        pts = torch.tensor([s.objectives[:] for s in algo.result], dtype=torch.float64)
        _, front = pareto_filter_max_2d(pts)
        hv = hypervolume_2d(front)
        return dict(
            algorithm="NSGAII(population_size=40, nfe=4000, seed=0)",
            n_nondominated=int(len(front)),
            hypervolume=hv,
            hv_gap=oracle_hv - hv,
            seconds=elapsed,
        )

    if name == "paretoset":
        return dict(status="NOT_RUN", reason="Pareto non-dominated filter only, not a multi-objective optimizer")

    return dict(status="NOT_RUN", reason="no default 2-objective EA smoke configured")


def _venv_python(folder: str) -> Path:
    if os.name == "nt":
        return Path(folder) / "Scripts" / "python.exe"
    return Path(folder) / "bin" / "python"


def check_pypi(name: str, oracle_hv: float, ctx: dict[str, float]) -> dict:
    try:
        with urlopen(f"https://pypi.org/pypi/{name}/json", timeout=15) as resp:
            release = json.load(resp)
    except (HTTPError, URLError) as error:
        return dict(install=f"NOT_RUN: PyPI error {error}", smoke="NOT_RUN")

    info = release["info"]
    urls = release.get("urls") or []
    release_date = min((f["upload_time_iso_8601"] for f in urls), default="")[:10]
    lic = info.get("license_expression") or info.get("license") or next(
        (c.split(" :: ")[-1] for c in (info.get("classifiers") or []) if c.startswith("License ::")),
        None,
    )
    if lic and len(lic) > 80:
        lic = lic.splitlines()[0][:80]
    data = dict(
        version=info["version"],
        date=release_date,
        license=lic,
        python=info.get("requires_python"),
        torch=[r for r in (info.get("requires_dist") or []) if r.lower().startswith("torch")],
    )
    with tempfile.TemporaryDirectory(prefix=f"p15-{name}-") as folder:
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", folder], check=True, timeout=45)
        child = _venv_python(folder)
        site = subprocess.check_output(
            [str(child), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
            timeout=20,
        ).strip()
        (Path(site) / "host-torch.pth").write_text(sysconfig.get_path("purelib") + "\n", encoding="utf-8")
        try:
            subprocess.run(
                [str(child), "-m", "pip", "install", "--no-input", f"{name}=={data['version']}"],
                check=True,
                timeout=120,
                text=True,
                capture_output=True,
            )
            data["install"] = "PASS"
        except subprocess.TimeoutExpired:
            return dict(**data, install="FAIL: 120 s pip limit", smoke="NOT_RUN")
        except subprocess.CalledProcessError as error:
            errs = [ln for ln in error.stderr.splitlines() if ln.startswith("ERROR:")]
            return dict(**data, install="FAIL: " + " ".join(errs or error.stderr.splitlines()[-1:]), smoke="NOT_RUN")

        if name in ("pymoo", "platypus-opt"):
            try:
                out = subprocess.check_output(
                    [str(child), __file__, "--smoke", name, json.dumps(dict(oracle_hv=oracle_hv, ctx=ctx))],
                    timeout=90,
                    text=True,
                    stderr=subprocess.PIPE,
                )
                data["smoke"] = json.loads(out)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                msg = (
                    error.stderr.strip().splitlines()[-1]
                    if isinstance(error, subprocess.CalledProcessError) and error.stderr.strip()
                    else "90 s smoke limit"
                )
                data["smoke"] = f"FAIL: {msg}"
        elif name == "paretoset":
            data["smoke"] = "NOT_RUN: Pareto filter library only (no evolutionary optimizer)"
        else:
            data["smoke"] = "NOT_RUN: interactive MCDM framework without a single default 2-objective EA"
    return data


def check_cran(name: str) -> dict:
    url = f"https://cran.r-project.org/web/packages/{name}/index.html"
    try:
        req = Request(url, headers={"User-Agent": "TorchOED-P15-Reuse/1.0"})
        with urlopen(req, timeout=20) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except (HTTPError, URLError) as error:
        return dict(url=url, error=str(error))

    def field(label: str) -> str | None:
        m = re.search(rf"<td>{re.escape(label)}:</td>\s*<td>(.*?)</td>", html, re.S)
        if not m:
            return None
        txt = re.sub(r"<[^>]+>", "", m.group(1))
        return " ".join(txt.split())

    return dict(
        url=url,
        version=field("Version"),
        depends=field("Depends"),
        published=field("Published"),
        license=field("License"),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 4 and sys.argv[1] == "--smoke":
        payload = json.loads(sys.argv[3])
        print(json.dumps(run_candidate_smoke(sys.argv[2], payload["oracle_hv"], payload["ctx"])))
    else:
        ora = run_oracle()
        ctx = {k: ora[k] for k in ("w_d", "det_d", "w_a_grid", "tr_a_grid", "w_a_gs", "tr_a_gs")}
        print(
            json.dumps(
                dict(
                    main=MAIN,
                    os=platform.platform(),
                    python=platform.python_version(),
                    torch=torch.__version__,
                    oracle=ora,
                )
            ),
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_pypi = [pool.submit(check_pypi, n, ora["hypervolume"], ctx) for n in PYPI_PACKAGES]
            f_cran = [pool.submit(check_cran, n) for n in CRAN_PACKAGES]
            for name, fut in zip(PYPI_PACKAGES, f_pypi):
                print(json.dumps({name: fut.result()}), flush=True)
            for name, fut in zip(CRAN_PACKAGES, f_cran):
                print(json.dumps({f"CRAN:{name}": fut.result()}), flush=True)
