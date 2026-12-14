"""Compare §250 and §253 on P11-C5 through C7 and write the recorded report."""

import importlib.util
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

import torch

from torchoed.operators.information import _apriori_constants, _sensitivities_f32, _sensitivities_f32_apriori

ROOT = Path(__file__).resolve().parents[2]
MAIN = "64f022fd8d73261da7f529eefa79ded61d1230be"


def worker(case, method):
    spec = importlib.util.spec_from_file_location("frozen", ROOT / "benchmarks/p11/cases.py")
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    torch.set_num_threads(1)
    m, p = frozen.SHAPES[case - 5]
    F, _ = frozen.inputs(m, p, 171400 + case - 5)
    M = F.mT @ F / m

    def reference():
        return (F * torch.linalg.solve(M, F.mT).mT).sum(-1)

    fn = {"float64": reference, "residual": lambda: _sensitivities_f32(F, M),
          "apriori": lambda: _sensitivities_f32_apriori(F, M)}[method]
    rss_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    fn()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    data = dict(m=m, p=p, seconds=statistics.median(times),
                peak_mib=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss_start) / 1024)
    if method != "float64":
        d = reference()
        U = d.max().clamp_min(p)
        epsilon = U - p
        threshold = U / (1 + epsilon/2 + (epsilon * (4 + epsilon - 4/p)).sqrt()/2)
        eta = result["upper"] * (1 - result["delta"]) - result["d"]
        if method == "apriori":
            constants = _apriori_constants(torch.linalg.cholesky(M))
            _, _, _, C = constants
            coefficient = torch.nextafter((C/(1-2**-24)).float(), F.new_tensor(float("inf")).float())
            eta = (coefficient * result["d"].float()).double()
            data["constants"] = [float(x) for x in constants]
        error = (result["d"] - d).abs()
        ratios = torch.where(eta > 0, error / eta, 0.)
        data.update(max_ratio=float(ratios.max()), median_ratio=float(ratios.median()),
                    reference_screen=int((d < threshold).sum()), certified_screen=int(result["screen"].sum()),
                    efficiency=float(result["efficiency_lower"]))
    print(json.dumps(data))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(int(sys.argv[1]), sys.argv[2])
        sys.exit(0)
    begin = time.monotonic()
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    lines = ["# P11 certified float32 sensitivities", "",
             f"{cpu}, one Torch thread, {platform.platform()}, Python {platform.python_version()}, "
             f"Torch {torch.__version__}, main `{MAIN}`.", "",
             "Run `PYTHONPATH=src python reports/p11-f32-apriori/run.py` from the repository root on Linux. "
             "Candidates come from the frozen recipes. Information uses uniform weights as specified for this report. "
             "Timings are CPU wall-clock medians of three calls after one warm-up, with no synchronization. "
             "Memory is the process peak RSS increase after constructing the input. Screening and the error ratios "
             "are measured on the certified row.", "",
             "| Case | Shape | Method | Seconds | Peak increase MiB | Max ratio | Median ratio | Float64 / certified screened | Efficiency lower | K, e, h, C |",
             "|---|---|---|---:|---:|---:|---:|---|---:|---|"]
    comparisons = {"float64": [], "residual": []}
    for case in (5, 6, 7):
        seconds = {}
        for method in ("float64", "residual", "apriori"):
            raw = subprocess.check_output([sys.executable, __file__, str(case), method], text=True,
                                          timeout=min(300, 1170 - (time.monotonic() - begin)))
            row = json.loads(raw)
            seconds[method] = row["seconds"]
            extras = (f"{row['max_ratio']:.6g} | {row['median_ratio']:.6g} | "
                      f"{row['reference_screen']} / {row['certified_screen']} | {row['efficiency']:.9g}"
                      if method != "float64" else "— | — | — | —")
            constants = ", ".join(f"{item:.6g}" for item in row.get("constants", [])) or "—"
            lines.append(f"| C{case} | {row['m']} × {row['p']} | {method} | {row['seconds']:.6g} | "
                         f"{row['peak_mib']:.6g} | {extras} | {constants} |")
        for reference in comparisons:
            comparisons[reference].append(seconds[reference]/seconds["apriori"])
    for reference, ratios in comparisons.items():
        cells = ", ".join(f"{ratio:.3g}×" for ratio in ratios)
        lines.extend(["", f"The {reference}/a-priori wall ratios were {cells} for C5–C7."])
    lines.extend(["", f"Total wall time: {time.monotonic() - begin:.2f} s."])
    Path(__file__).with_name("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
