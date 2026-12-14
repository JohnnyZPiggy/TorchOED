"""Check package metadata and test reuse on a binary decision with exact EVSI."""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import tempfile
import time
from urllib.request import urlopen

BASE = "aff5c0501fb4921bc97e13e9b51f266c7494ab0a"


def exact():
    prior = Fraction(3, 5), Fraction(2, 5)
    likelihood = Fraction(1, 5), Fraction(9, 10)
    joint = [[prior[k] * chance for k, chance in enumerate(l)] for l in
             (tuple(1 - q for q in likelihood), likelihood)]
    return sum(map(max, joint), Fraction()) - max(prior)


def pyro_smoke():
    import pyro
    import torch
    from pyro.infer.enum import iter_discrete_traces

    prior = torch.tensor([.6, .4], dtype=torch.float64)
    p = torch.tensor([.2, .9], dtype=prior.dtype)
    def model():
        theta = pyro.sample("theta", pyro.distributions.Categorical(prior), infer={"enumerate": "sequential"})
        pyro.sample("y", pyro.distributions.Bernoulli(p[theta]), infer={"enumerate": "sequential"})
    joint = torch.zeros((2, 2), dtype=prior.dtype)
    for trace in iter_discrete_traces("flat", model):
        theta, y = (int(trace.nodes[key]["value"]) for key in ("theta", "y"))
        joint[y, theta] += trace.log_prob_sum().exp()
    return float(joint.max(1).values.sum() - prior.max())


def botorch_smoke():
    import torch
    from botorch.acquisition import qKnowledgeGradient
    from botorch.models.deterministic import GenericDeterministicModel

    prior = torch.tensor([.6, .4], dtype=torch.float64)
    likelihood = torch.tensor([.2, .9], dtype=prior.dtype)
    joint = torch.stack((prior * (1 - likelihood), prior * likelihood))
    predictive = joint.sum(-1)
    probabilities = torch.repeat_interleave(joint / predictive[:, None],
                                            (25 * predictive).round().long(), dim=0)
    actions = probabilities.argmax(-1)
    class ToyModel(GenericDeterministicModel):
        def fantasize(self, X, sampler, **kwargs):
            def outcomes(x):
                a = x[..., 0].long()
                support = probabilities.reshape((len(actions),) + (1,) * (a.ndim - 1) + (2,))
                return support.expand(*a.shape, 2).gather(-1, a.unsqueeze(-1))
            return GenericDeterministicModel(outcomes)
    model = ToyModel(lambda x: prior[x[..., 0].long()].unsqueeze(-1))
    acquisition = qKnowledgeGradient(model, num_fantasies=25, current_value=prior.max())
    points = torch.cat((actions.new_zeros(1), actions)).to(prior).reshape(1, 26, 1)
    return float(acquisition(points).detach())


def child(name):
    import torch
    torch.set_num_threads(1)
    start = time.perf_counter()
    value = {"botorch": botorch_smoke, "pyro-ppl": pyro_smoke}[name]()
    return dict(value=value, absolute_error=abs(value - float(exact())),
                seconds=time.perf_counter() - start, torch=torch.__version__,
                installed=importlib.metadata.version(name))


def check(name):
    with urlopen(f"https://pypi.org/pypi/{name}/json", timeout=20) as response:
        metadata = json.load(response)
    info = metadata["info"]
    version = info["version"]
    result = dict(version=version, date=min(url["upload_time_iso_8601"] for url in metadata["urls"])[:10],
                  license=info["license_expression"] or info["license"] or
                  next((item.split(" :: ")[-1] for item in info["classifiers"]
                        if item.startswith("License ::")), None),
                  python=info["requires_python"],
                  torch=[req for req in info["requires_dist"] or [] if req.lower().startswith("torch")])
    if name == "cvxpylayers":
        return dict(**result, install="P12 reuse evidence", smoke="NOT_RUN: assessed in P12")
    if name == "ax-platform":
        return dict(**result, install="NOT_RUN: Ax provides orchestration over BoTorch",
                    smoke="NOT_RUN: no separate native binary EVSI objective identified")
    with tempfile.TemporaryDirectory(prefix=f"p13-{name}-") as path:
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", path], check=True, timeout=75)
        python = Path(path) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        target = subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True, timeout=20).strip()
        # Share the existing CPU Torch installation; each candidate and its other
        # requirements install into a separate throw-away environment.
        (Path(target) / "host-torch.pth").write_text(sysconfig.get_path("purelib") + "\n")
        def pip(*args, timeout=200):
            return subprocess.run([str(python), "-m", "pip", "install", *args],
                                  check=True, capture_output=True, text=True, timeout=timeout)
        try:
            pip(f"{name}=={version}")
            result["install"] = "PASS"
        except subprocess.CalledProcessError as error:
            lines = [line for line in error.stderr.splitlines() if line.startswith("ERROR:")]
            result["install"] = "FAIL: " + ("; ".join(lines) if lines else error.stderr.strip())
        except subprocess.TimeoutExpired:
            result["install"] = "FAIL: 200 s pip subprocess limit"
        if result["install"] != "PASS":
            result["smoke"] = "NOT_RUN: installation failed"
        elif name == "pyepo":
            result["smoke"] = "NOT_RUN: supervised decision losses do not define an experiment or posterior"
        else:
            try:
                output = subprocess.check_output([str(python), __file__, "--smoke", name],
                                                 text=True, stderr=subprocess.PIPE, timeout=40)
                result["smoke"] = json.loads(output)
            except subprocess.CalledProcessError as error:
                result["smoke"] = "FAIL: " + error.stderr.strip().splitlines()[-1]
            except subprocess.TimeoutExpired:
                result["smoke"] = "NOT_RUN: 40 s smoke cap"
        return result


def cpu_model():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        print(json.dumps(child(sys.argv[2])))
    else:
        import torch
        candidates = ("botorch", "pyro-ppl", "pyepo", "cvxpylayers", "ax-platform")
        print(json.dumps(dict(evsi=str(exact()), environment=dict(cpu=cpu_model(),
                              os=platform.platform(), python=platform.python_version(),
                              torch=torch.__version__, main=BASE))))
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {name: pool.submit(check, name) for name in candidates}
            for name, future in futures.items():
                print(json.dumps({name: future.result()}), flush=True)
        print(json.dumps({"torch.func": "P12 reuse evidence; no separate installation or smoke"}))
