"""Isolated CPU smoke checks for the common P12 entropy-regularized D design."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import urlopen
import venv

import torch

TAU = .1
DTYPE = torch.float64
PACKAGES = {
    "torch.func": "torch", "torchopt": "torchopt", "theseus-ai": "theseus-ai",
    "cvxpylayers": "cvxpylayers", "qpth": "qpth", "diffcp": "diffcp",
    "torch-implicit": "torch-implicit",
}
HERE = Path(__file__).resolve()


def tensor(value):
    return torch.tensor(value, dtype=DTYPE)


def scores(w, theta):
    x = tensor([-1., 0., 1.])
    F = torch.stack((torch.ones_like(x), theta * x), dim=1)
    return (F.mT * torch.linalg.solve(F.mT @ (w[:, None] * F), F.mT)).sum(0)


def fixed_point(theta):
    w = tensor([1 / 3] * 3)
    for _ in range(2000):
        update = .25 * torch.softmax(scores(w, theta) / TAU, dim=0) + .75 * w
        if (w - update).abs().max() <= 1e-14:
            return update
        w = update
    raise RuntimeError("plain-torch fixed-point solve did not reach 1e-14")


def value(theta, w):
    # The symmetric designs have determinant theta² times their total endpoint mass.
    return (theta.square() * (w[0] + w[2])).log()


def logit_residual(beta, theta):
    mass = beta.sigmoid()
    scale = theta.square()
    return beta - math.log(2) - scale / (TAU * scale * mass)


def root(theta):
    w = fixed_point(theta)
    return torch.logit(w[[0, 2]].sum()).reshape(1)


def logit_weights(beta):
    mass = beta.sigmoid().squeeze()
    return torch.stack((mass / 2, 1 - mass, mass / 2))


def smoke(name):
    if name == "qpth":
        return {"status": "NOT_RUN", "reason": "The QP interface does not represent exact log/entropy terms"}
    if name == "torch-implicit":
        return {"status": "NOT_RUN", "reason": "No verified differentiation interface for this named distribution"}
    theta = tensor(1.).requires_grad_()
    start = monotonic()
    if name == "torch.func":
        def fn(a):
            beta = tensor([math.log(2) + 1 / TAU])
            for _ in range(12):
                beta = beta - logit_residual(beta, a)
            return value(a, logit_weights(beta))
        derivative = torch.func.jacrev(fn)(theta)
        output, pullback = torch.func.vjp(fn, theta)
        vjp = pullback(torch.ones_like(output))[0]
        _, tangent = torch.func.linearize(fn, theta)
        forward = tangent(torch.ones_like(theta))
        if not torch.allclose(torch.stack((derivative, vjp, forward)), derivative.expand(3), atol=1e-12, rtol=0):
            raise ValueError("torch.func derivative routes disagree")
    elif name == "torchopt":
        import torchopt

        @torchopt.diff.implicit.custom_root(logit_residual, argnums=(1,))
        def solve(initial, hyper):
            del initial
            return root(hyper)

        beta = solve(tensor([0.]), theta)
        derivative, = torch.autograd.grad(value(theta, logit_weights(beta)), theta)
    elif name == "theseus-ai":
        import theseus as th

        beta = th.Vector(tensor([[10.]]), name="beta")
        hyper = th.Variable(tensor([[1.]]), name="theta")
        cost = th.AutoDiffCostFunction(
            [beta], lambda optim_vars, aux_vars: logit_residual(optim_vars[0].tensor, aux_vars[0].tensor),
            1, aux_vars=[hyper], name="stationarity",
        )
        objective = th.Objective(dtype=DTYPE)
        objective.add(cost)
        layer = th.TheseusLayer(th.GaussNewton(objective, max_iterations=20, abs_err_tolerance=1e-13))
        solution, _ = layer.forward({"beta": tensor([[10.]]), "theta": theta.reshape(1, 1)},
                                    optimizer_kwargs={"backward_mode": "implicit"})
        derivative, = torch.autograd.grad(value(theta, logit_weights(solution["beta"])), theta)
    elif name == "cvxpylayers":
        import cvxpy as cp
        from cvxpylayers.torch import CvxpyLayer

        mass = cp.Variable()
        scaled = cp.Variable()
        scale = cp.Parameter(nonneg=True)
        problem = cp.Problem(cp.Maximize(cp.log(scaled) + TAU * (
            2 * cp.entr(mass / 2) + cp.entr(1 - mass))), [scaled == scale * mass])
        layer = CvxpyLayer(problem, parameters=[scale], variables=[scaled])
        z, = layer(theta.square(), solver_args={"eps": 1e-9, "max_iters": 100_000})
        derivative, = torch.autograd.grad(z.log(), theta)
    else:
        import diffcp
        import numpy as np
        from scipy import sparse

        # Variables (mass, scaled mass, log cap, endpoint entropy cap, middle entropy cap).
        A = sparse.csc_matrix([
            [-1., 1., 0., 0., 0.],
            [0., 0., -1., 0., 0.], [0., 0., 0., 0., 0.], [0., -1., 0., 0., 0.],
            [0., 0., 0., -1., 0.], [-1., 0., 0., 0., 0.], [0., 0., 0., 0., 0.],
            [0., 0., 0., 0., -1.], [1., 0., 0., 0., 0.], [0., 0., 0., 0., 0.],
        ])
        b = np.array([0., 0., 1., 0., 0., 0., 2., 0., 1., 1.])
        c = np.array([0., 0., -1., -TAU, -TAU])
        primal, _, _, jvp, _ = diffcp.solve_and_derivative(A, b, c, {"z": 1, "ep": 3}, eps=1e-9)
        dA = A.copy()
        dA.data[:] = 0
        dA[0, 0] = -2.
        dx, _, _ = jvp(dA, np.zeros_like(b), np.zeros_like(c))
        derivative = dx[1] / primal[1]
    python_package = PACKAGES[name]
    return {"status": "PASS", "version": metadata.version(python_package),
            "derivative": float(derivative), "seconds": monotonic() - start}


def command(args, env, timeout):
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace") as child:
        try:
            out, err = child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True, timeout=10)
            else:
                child.kill()
            return {"status": "FAIL", "error": f"Timed out at {timeout} s"}
    if child.returncode:
        errors = [x.strip() for x in err.splitlines() if re.match(r"\s*(?:ERROR|error|[A-Za-z]+Error):", x)]
        return {"status": "FAIL", "error": "\n".join(errors or err.splitlines()[-8:])}
    return {"status": "PASS", "stdout": out.strip()}


def check(item):
    name, package = item
    url = f"https://pypi.org/pypi/{package}/json"
    result = {"name": name, "url": url}
    try:
        with urlopen(url, timeout=15) as response:
            data = json.load(response)
        info = data["info"]
        result["metadata"] = {
            "latest": info["version"], "python": info["requires_python"],
            "release": min((file["upload_time_iso_8601"] for file in data["urls"]), default=None),
            "licence": info.get("license_expression") or info.get("license"),
            "torch_requirement": [r for r in info.get("requires_dist") or [] if re.match(r"(?i)^torch(?:[^a-z_-]|$)", r)],
        }
    except OSError as exc:
        result["metadata"] = {"error": str(exc)}
    with TemporaryDirectory(prefix="p12-reuse-") as directory:
        venv.EnvBuilder(with_pip=True).create(directory)
        vpython = Path(directory) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = {**os.environ, "PYTHONPATH": str(Path(torch.__file__).parents[1])}
        spec = f"torch=={torch.__version__.split('+')[0]}" if package == "torch" else package
        result["install"] = command([str(vpython), "-m", "pip", "--isolated", "install",
                                     "--index-url", "https://pypi.org/simple", spec], env, 150)
        if result["install"]["status"] == "PASS":
            worker = command([str(vpython), str(HERE), "--smoke", name], env, 120)
            result["smoke"] = json.loads(worker["stdout"].splitlines()[-1]) if worker["status"] == "PASS" else worker
        else:
            result["smoke"] = {"status": "NOT_RUN", "reason": "Installation failed"}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--cpu")
    p.add_argument("--main-sha")
    p.add_argument("--smoke", choices=PACKAGES)
    p.add_argument("--only", choices=PACKAGES)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.smoke:
        print(json.dumps(smoke(args.smoke)))
    else:
        start = monotonic()
        plus, minus = tensor(1 + 1e-6), tensor(1 - 1e-6)
        reference = float((value(plus, fixed_point(plus)) - value(minus, fixed_point(minus))) / 2e-6)
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(check, [(args.only, PACKAGES[args.only])] if args.only else PACKAGES.items()))
        for row in rows:
            if row["smoke"]["status"] == "PASS":
                row["smoke"]["abs_error"] = abs(row["smoke"]["derivative"] - reference)
        result = {"fd": reference, "elapsed_seconds": monotonic() - start, "cpu": args.cpu, "main_sha": args.main_sha,
                  "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__, "rows": rows}
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
