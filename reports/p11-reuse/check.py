"""Record PyPI metadata and isolated accelerator installation and smoke checks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import urlopen
import venv

import torch

CANDIDATES = {
    "torch.compile": "torch", "triton": "triton", "pykeops": "pykeops",
    "linear_operator": "linear-operator", "torch_sparse": "torch-sparse",
    "torch.sparse": "torch", "cupy": "cupy", "opt_einsum": "opt-einsum",
}
SMOKE = {
    "torch.compile": ("torch", 'x = torch.arange(12, dtype=torch.float64).reshape(4, 3); '
                      'op = torch.compile(lambda a: a.square().sum(-1)); '
                      'got, expected = op(x), x.square().sum(-1)'),
    "pykeops": ("pykeops", 'from pykeops.torch import LazyTensor; '
                'x = torch.randn(100_000, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(1704)); '
                'a = torch.linspace(1, 2, 10, dtype=x.dtype); '
                'got = (LazyTensor(x[:, None, :]) * LazyTensor((a * x)[:, None, :])).sum(-1).sum(1).flatten(); '
                'expected = (x.square() * a).sum(-1)'),
    "linear_operator": ("linear_operator", 'from linear_operator.operators import DenseLinearOperator; '
                         'a = torch.eye(4, dtype=torch.float64) + .1; x = torch.arange(4, dtype=a.dtype); '
                         'got, expected = DenseLinearOperator(a).matmul(x), a @ x'),
    "torch_sparse": ("torch_sparse", 'from torch_sparse import spmm; '
                     'ij = torch.tensor([[0, 1], [0, 1]]); a = torch.tensor([2., 3.], dtype=torch.float64); '
                     'x = torch.ones((2, 1), dtype=a.dtype); got, expected = spmm(ij, a, 2, 2, x), a[:, None] * x'),
    "torch.sparse": ("torch", 'a = torch.diag(torch.arange(1, 5, dtype=torch.float64)); '
                     'x = torch.ones((4, 1), dtype=a.dtype); '
                     'got, expected = torch.sparse.mm(a.to_sparse(), x), a @ x'),
    "opt_einsum": ("opt_einsum", 'import opt_einsum; '
                    'a = torch.arange(12, dtype=torch.float64).reshape(4, 3); '
                    'got, expected = opt_einsum.contract("mi,mj->ij", a, a, backend="torch"), a.T @ a'),
}


def launch(command, env, timeout):
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout,
                                encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "error": f"Timed out after {timeout} seconds"}
    if result.returncode:
        lines = result.stderr.strip().splitlines() or result.stdout.strip().splitlines()
        errors = [line.strip() for line in lines if line.lstrip().startswith(("ERROR:", "error:", "RuntimeError:", "ModuleNotFoundError:"))]
        return {"status": "FAIL", "error": "\n".join(errors or lines[-8:]), "exit": result.returncode}
    return {"status": "PASS", "stdout": result.stdout.strip()}


def metadata(package):
    url = f"https://pypi.org/pypi/{package}/json"
    try:
        with urlopen(url, timeout=15) as response:
            data = json.load(response)
    except OSError as error:
        return {"url": url, "error": str(error)}
    info = data["info"]
    release = [file["upload_time_iso_8601"] for file in data["urls"]]
    return {
        "url": url, "version": info["version"], "release": min(release) if release else None,
        "license": info.get("license_expression") or info.get("license"),
        "python": info.get("requires_python"), "requires_dist": info.get("requires_dist"),
        "project_urls": info.get("project_urls"),
    }


def check(item):
    name, package = item
    info = metadata(package)
    output = {"name": name, "metadata": info}
    with TemporaryDirectory(prefix="p11-reuse-") as tmp:
        destination = Path(tmp)
        venv.EnvBuilder(with_pip=True).create(destination)
        python = destination / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = {**os.environ, "PYTHONPATH": str(Path(torch.__file__).resolve().parents[1]),
               "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        spec = f"torch=={torch.__version__.split('+')[0]}" if package == "torch" else package
        output["install"] = launch(
            [str(python), "-m", "pip", "--isolated", "install", "--index-url", "https://pypi.org/simple", spec],
            env, 150,
        )
        if name not in SMOKE:
            output["smoke"] = {"status": "NOT_RUN", "reason": "CUDA-only candidate in this CPU check"}
        elif output["install"]["status"] != "PASS":
            output["smoke"] = {"status": "NOT_RUN", "reason": "Installation failed"}
        else:
            module, expr = SMOKE[name]
            command = (
                'import importlib.metadata as md, json, time, torch; torch.set_num_threads(1); '
                'start = time.perf_counter(); ' + expr +
                f'; print(json.dumps(dict(version=md.version({module!r}), '
                'seconds=time.perf_counter()-start, max_abs=float((got-expected).abs().max()))))'
            )
            result = launch([str(python), "-c", command], env, 90)
            if result["status"] == "PASS":
                result.update(json.loads(result.pop("stdout").splitlines()[-1]))
            output["smoke"] = result
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--main-sha", required=True)
    args = parser.parse_args()
    start = monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(check, CANDIDATES.items()))
    result = {"environment": {"cpu": args.cpu, "os": platform.platform(),
                              "python": platform.python_version(), "torch": torch.__version__,
                              "main_sha": args.main_sha},
              "elapsed_seconds": monotonic() - start, "rows": rows}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
