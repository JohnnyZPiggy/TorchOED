"""Frozen §235 exponential-decay reference reproduction, issue #1645."""
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

DT = torch.float64
CASES = (
    (1., 5., [0., .232088419035683, 1.], [.457570413423764, .345080002267135, .197349584309102],
     [1., 2.432731769632275, 5.], [.512444706252180, .047119646856399, .440435646891421],
     .787540590680549, .402359478108525, .731418964983838),
    (1., 20., [0., .063623959622229, .273828504514910, .899756997948185],
     [.420109062238902, .301914206350974, .148465674098937, .129511057311187],
     [1., 3.602989340084437, 7.124592289882516, 20.],
     [.326790428870315, .214320358869282, .185165414864571, .273723797395832],
     .690911796668888, .157670119660736, .366073773679573),
    (.5, 4., [0., .254034126020173, 1.], [.447540980068453, .329455343898600, .223003676032947],
     [.5, 4.], [.498129358308653, .501870641691347], .778658996106870, .538941246034254, .678670635144767),
)
ROOT = Path(__file__).resolve().parent


def grid(lo, hi, atoms, n):
    return torch.cat((torch.logspace(math.log10(lo), math.log10(hi), n, dtype=DT),
                      torch.tensor([lo, hi, *atoms], dtype=DT))).unique()


def features(x, b):
    y = torch.exp(-b[..., None] * x)
    return torch.stack((y, -x*y), -1)


def rescore(x, w, b):
    x, w = x[w > 0], w[w > 0]
    i, j = torch.triu_indices(len(x), len(x), 1)
    du = (x[i] - x[j]).square() * w[i] * w[j]
    sx = x[i] + x[j]
    det = torch.cat([torch.exp(-2 * z[:, None] * sx) @ du
                     for z in b.split(max(1, min(1024, 1_000_000 // max(1, len(i)))))])
    t = (1/b).clamp(max=1.)
    eff = (det / (.25 * t.square() * torch.exp(-2*b*t))).sqrt()
    idx = eff.argmin()
    return float(eff[idx]), float(b[idx])


def run_row(index, method):
    from torchoed import maximin_design, box_hessian_bounds
    from torchoed.robust import box_maximin_design

    lo, hi, points, _, atoms, _, ref, _, _ = CASES[index]
    x = torch.cat((torch.arange(1001, dtype=DT)/1000, torch.tensor(points, dtype=DT))).unique()
    tick = time.perf_counter()
    if method == "finite":
        r = maximin_design(features(x, grid(lo, hi, atoms, 200)), "D", tol=1e-6, max_iter=2000)
    else:
        r = box_maximin_design(
            lambda theta: features(x, theta[1]),
            lambda l, h: box_hessian_bounds("exp_decay", x, l, h),
            torch.tensor([1., lo], dtype=DT), torch.tensor([1., hi], dtype=DT),
            eps=.01, tol=1e-4, max_boxes=16,
        )
    seconds = time.perf_counter() - tick
    b = grid(lo, hi, atoms, 100_000)
    value, where = rescore(x, r["weights"], b)
    verdict = "MATCH" if value >= ref - .001 else "NO MATCH"
    fine = None
    if value > ref + 1e-9:
        fine, _ = rescore(x, r["weights"], grid(lo, hi, atoms, 200_000))
        verdict = "FAIL (bug)" if fine > ref + 1e-9 else "GRID RESOLUTION"
    certificate = {k: (v if not isinstance(v, float) or math.isfinite(v) else str(v))
                   for k, v in r.items() if isinstance(v, (int, float, str))}
    print(json.dumps(dict(seconds=seconds, rescore=value, minimizing_b=where, interior=lo < where < hi,
                          refined_rescore=fine, verdict=verdict, certificate=certificate), allow_nan=False))


def main():
    start = time.monotonic()
    model = subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                    text=True, timeout=15).strip() if sys.platform == "win32" else platform.processor()
    data = dict(environment=dict(cpu=model, torch=torch.__version__, python=platform.python_version(),
                                 threads=1), rows=[])
    for i, (lo, hi, *_) in enumerate(CASES):
        for method in ("finite", "box"):
            remaining = 1780 - (time.monotonic()-start)
            timeout = min(300, remaining) if method == "box" else remaining
            row = dict(interval=[lo, hi], method=method)
            if timeout <= 0:
                row.update(verdict="NOT_RUN", reason="whole-run budget exhausted")
            else:
                tick = time.monotonic()
                try:
                    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(i), method],
                                          capture_output=True, text=True, timeout=timeout)
                    if proc.returncode:
                        row.update(verdict="FAIL", reason=proc.stderr.strip().splitlines()[-1],
                                   seconds=time.monotonic()-tick)
                    else:
                        row.update(json.loads(proc.stdout))
                except subprocess.TimeoutExpired:
                    row.update(verdict="NOT_RUN", reason="row or whole-run budget exhausted",
                               seconds=time.monotonic()-tick)
            data["rows"].append(row)
            (ROOT/"results.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
            print(json.dumps(row), flush=True)
    lines = ["# §235 exponential-decay maximin reproduction", "", str(data["environment"]), "",
             "Command: `python reports/p9-expdecay-maximin-exit/bench.py`.",
             "finite-scenario solve budget-limited (max_iter 2000): not converged unless reason = certified.",`n             "Box B&B is budget-limited (tol 1e-4, max_boxes 16) and does not certify the continuum.", "",
             "|b interval|Method|Seconds|Efficiency|Minimizing b|Interior|Verdict|",
             "|---|---|---:|---:|---:|---|---|"]
    for r in data["rows"]:
        lines.append("|{interval}|{method}|{seconds}|{rescore}|{minimizing_b}|{interior}|{verdict}|".format_map(
            {**dict(seconds="", rescore="", minimizing_b="", interior=""), **r}))
    if any(r["verdict"] != "MATCH" for r in data["rows"]):
        lines += ["", "Next change to try: diagnose unfinished solves within a separate scoped experiment before changing the reference grid."]
    (ROOT/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) > 1:
        run_row(int(sys.argv[1]), sys.argv[2])
    else:
        main()
