"""Freeze three downstream-utility cases before evaluating any design policy."""

import argparse
import ctypes
import hashlib
import json
from math import comb
from pathlib import Path
import platform
import sys

import torch

FROZEN = "2026-12-14"
D = torch.float64
MANIFEST = Path(__file__).with_name("cases.json")


def binomial(n, p):
    return [comb(n, y) * p**y * (1-p)**(n-y) for y in range(n+1)]


def cases():
    states = torch.arange(21)
    orders = states[:, None]
    news = []
    for radius in (0, 2, 5):
        observations = (states[:, None] + torch.arange(-radius, radius + 1)).clamp(0, 20)
        p = torch.zeros((21, 21), dtype=D)
        p.scatter_add_(1, observations, torch.ones_like(observations, dtype=D))
        news.append(p / (2 * radius + 1))
    yield ("P13-C1", "Newsvendor with clipped additive demand observations",
           torch.tensor(binomial(20, .4), dtype=D),
           (5 * torch.minimum(orders, states) - 3 * orders).to(D),
           news, torch.tensor([2., .8, .2], dtype=D))

    levels = torch.arange(1, 11)
    tests = [torch.tensor([binomial(10, .95 if theta >= price else .05)
                           for theta in range(1, 11)], dtype=D) for price in (3, 6)]
    both = (tests[0][:, :, None] * tests[1][:, None, :]).reshape(10, 121)
    yield ("P13-C2", "Pricing with independent buyer-count experiments",
           torch.full((10,), .1, dtype=D),
           (levels[:, None] * (levels[:, None] <= levels)).to(D),
           [*tests, both], torch.tensor([.5, .5, 1.], dtype=D))

    g = torch.Generator().manual_seed(1303)
    prior = torch.randn(5, generator=g, dtype=D).softmax(0)
    utility = (torch.randn(4, 5, generator=g, dtype=D) * 100).round() / 100
    tests = [(2 * torch.randn(5, 4, generator=g, dtype=D)).softmax(1) for _ in range(3)]
    yield ("P13-C3", "Seeded resource allocation with three experiments",
           prior, utility, tests, torch.tensor([.05, .1, .2], dtype=D))


def record(case):
    case_id, description, prior, utility, tests, cost = case
    assert abs(float(prior.sum()) - 1) <= 1e-15
    assert all(bool(((test.sum(1) - 1).abs() <= 1e-15).all()) for test in tests)
    sha = hashlib.sha256()
    assert sys.byteorder == "little"
    for tensor in (prior, utility, *tests):
        tensor = tensor.contiguous()
        assert tensor.dtype == D and tensor.device.type == "cpu"
        sha.update(ctypes.string_at(tensor.data_ptr(), tensor.nbytes))
    return dict(id=case_id, description=description, shapes=dict(pi=list(prior.shape), U=list(utility.shape),
                 P=[list(test.shape) for test in tests], c=list(cost.shape)), costs=cost.tolist(),
                sha256=sha.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    rows = list(map(record, cases()))
    if options.check:
        if rows != json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]:
            raise SystemExit("Frozen case manifest differs")
        print(f"Verified {len(rows)} frozen P13 cases on {platform.platform()}")
    else:
        data = dict(frozen=FROZEN, torch_version=torch.__version__, platform=platform.platform(), cases=rows)
        MANIFEST.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
