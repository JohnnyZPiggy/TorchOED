"""Bounded package and logdet probes for the P14 entry assessment."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import torch

MAIN = "64f022fd8d73261da7f529eefa79ded61d1230be"
PACKAGES = ("submodlib-py", "apricot-select", "cords", "deepcore", "data-selection", "traker")


def embeddings():
    return torch.randn(12, 4, generator=torch.Generator().manual_seed(1414), dtype=torch.float64)


def score(X, ids):
    rows = X[list(ids)]
    return float(torch.linalg.slogdet(torch.eye(4, dtype=X.dtype) + rows.mT@rows).logabsdet)


def oracle(X):
    exact = max(combinations(range(len(X)), 4), key=lambda ids: score(X, ids))
    greedy = []
    for _ in range(4):
        greedy.append(max((i for i in range(len(X)) if i not in greedy),
                          key=lambda i: score(X, [*greedy, i])))
    return dict(exact_ids=exact, exact=score(X, exact), greedy_ids=greedy, greedy=score(X, greedy))


def submodular_probe():
    from submodlib import LogDeterminantFunction

    X = embeddings()
    tick = time.perf_counter()
    selector = LogDeterminantFunction(n=len(X), mode="dense", lambdaVal=1.,
                                     sijs=(X@X.mT).numpy())
    ids = [int(i) for i, _ in selector.maximize(4, optimizer="NaiveGreedy", show_progress=False)]
    assert len(ids) == 4 and len(set(ids)) == 4
    value = score(X, ids)
    return dict(ids=ids, value=value, seconds=time.perf_counter()-tick,
                gap=abs(value-oracle(X)["exact"]))


def check(name):
    try:
        with urlopen(f"https://pypi.org/pypi/{name}/json", timeout=15) as response:
            release = json.load(response)
    except HTTPError as error:
        return dict(install=f"NOT_RUN: PyPI HTTP {error.code}", smoke="NOT_RUN")
    info = release["info"]
    data = dict(version=info["version"], date=min(f["upload_time_iso_8601"] for f in release["urls"])[:10],
                license=info.get("license_expression") or info.get("license") or next(
                    (c.split(" :: ")[-1] for c in info["classifiers"] if c.startswith("License ::")), None),
                python=info["requires_python"],
                torch=[r for r in info["requires_dist"] or [] if r.lower().startswith("torch")])
    with tempfile.TemporaryDirectory(prefix=f"p14-{name}-") as folder:
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", folder], check=True, timeout=30)
        child = Path(folder)/"bin/python"
        site = subprocess.check_output(
            [str(child), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True, timeout=15).strip()
        (Path(site)/"host-torch.pth").write_text(sysconfig.get_path("purelib")+"\n")
        try:
            subprocess.run([str(child), "-m", "pip", "install", *(["--only-binary=:all:"] if name == "submodlib-py" else []), f"{name}=={data['version']}"],
                           check=True, timeout=95, text=True, capture_output=True)
            data["install"] = "PASS"
        except subprocess.TimeoutExpired:
            return dict(**data, install="FAIL: 95 s pip limit", smoke="NOT_RUN")
        except subprocess.CalledProcessError as error:
            failures = [line for line in error.stderr.splitlines() if line.startswith("ERROR:")]
            return dict(**data, install="FAIL: " + " ".join(failures or error.stderr.splitlines()[-1:]),
                        smoke="NOT_RUN")
        if name == "submodlib-py":
            try:
                data["smoke"] = json.loads(subprocess.check_output(
                    [str(child), __file__, "--submodlib"], timeout=35, text=True, stderr=subprocess.PIPE))
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                data["smoke"] = f"FAIL: {error.stderr.strip().splitlines()[-1]}" if isinstance(
                    error, subprocess.CalledProcessError) else "NOT_RUN: 35 s smoke limit"
        else:
            data["smoke"] = "NOT_RUN: no maintained logdet selector identified in this package"
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 2:
        print(json.dumps(submodular_probe()))
    else:
        print(json.dumps(dict(main=MAIN, os=platform.platform(), python=platform.python_version(),
                              torch=torch.__version__, **oracle(embeddings()))), flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for name, data in zip(PACKAGES, pool.map(check, PACKAGES)):
                print(json.dumps({name: data}), flush=True)
