"""Issue #746: frozen, setup-inclusive CPU comparison; run with PYTHONPATH=src."""
import datetime
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch
from torchoed import approximate_design, exact_information, fedorov_exchange, round_and_polish

torch.set_num_threads(1)
OUT = Path(__file__).resolve().parent
OPTIONS = dict(max_iter=100, tile_size=64, max_elements=1_000_000)
def features(family, seed):
    if family == 'random40':
        return torch.randn(40, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    x = torch.linspace(-1, 1, int(family[4:]), dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), 1)

def measure(F, seed, path):
    n, p = F.shape
    ids = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    start = time.perf_counter()
    if path == 'warm':
        approx = approximate_design(F, 'D', tol=1e-9, max_iter=10000)
        result = round_and_polish(F, approx['weights'], n, **OPTIONS)
        search = result['search']
    else:
        result = search = fedorov_exchange(F, ids, allow_repeats=True, **OPTIONS)
    seconds = time.perf_counter() - start
    S = exact_information(F, result['ids'], allow_repeats=True)
    L = torch.linalg.cholesky(S)
    norms = torch.linalg.solve_triangular(L, F.mT, upper=False).square().sum(0)
    logdet = float(2 * L.diagonal().log().sum())
    return dict(status='PASS', seconds=seconds, ids=result['ids'].tolist(), logdet=logdet,
                common_bound=float(p / (n * norms.max())), accepted_swaps=search['accepted_swaps'],
                stop_reason=search['stop_reason'], approximate_iterations=approx['iterations'] if path == 'warm' else None,
                input_beta=result['input_efficiency_bound'] if path == 'warm' else None,
                warm_chained_bound=result['efficiency_bound'] if path == 'warm' else None)

def load():
    if os.name != 'nt':
        return dict(load_average=os.getloadavg())
    value = subprocess.check_output(['powershell', '-NoProfile', '-Command',
        "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter \"Name='_Total'\").PercentProcessorTime"], text=True)
    return dict(cpu_percent=int(value.strip()))
if __name__ == '__main__':
    if len(sys.argv) > 1:
        family, seed, path = sys.argv[1:]
        print(json.dumps(measure(features(family, int(seed)), int(seed), path), allow_nan=False))
        sys.exit()
    started = time.monotonic()
    git = lambda *args: subprocess.check_output(['git', *args], text=True).strip()
    data = dict(source_sha=git('log', '-1', '--format=%H', '--', 'src/torchoed'),
                adapter_sha=git('log', '-1', '--format=%H', '--', str(OUT / 'experiment.py')),
                started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='RUNNING', cases=[],
                environment=dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
                    cpu=os.environ.get('SAE_CPU_MODEL', platform.processor()), threads=torch.get_num_threads(),
                    OMP=os.environ.get('OMP_NUM_THREADS'), MKL=os.environ.get('MKL_NUM_THREADS')))
    oracle = torch.tensor([[1., -1.], [1., 0.], [1., 1.]], dtype=torch.float64)
    # Warm-ups use the accepted n=6 oracle, independently of the frozen timed inputs.
    fedorov_exchange(oracle, torch.tensor([0, 0, 1, 1, 2, 2]), allow_repeats=True, **OPTIONS)
    approx = approximate_design(oracle, 'D', tol=1e-9, max_iter=10000)
    round_and_polish(oracle, approx['weights'], 6, **OPTIONS)
    for family in ('grid21', 'grid101', 'random40'):
        for seed in range(5):
            case = dict(family=family, seed=seed, load_before=load())
            data['cases'].append(case)
            for path in (('cold', 'warm') if seed % 2 == 0 else ('warm', 'cold')):
                remaining = 1500 - (time.monotonic() - started)
                try:
                    child = subprocess.Popen([sys.executable, __file__, family, str(seed), path],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    try:
                        output, error = child.communicate(timeout=max(.001, remaining))
                    except subprocess.TimeoutExpired:
                        if os.name == 'nt': subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True)
                        else: child.kill()
                        child.communicate()
                        raise
                    if child.returncode: raise subprocess.CalledProcessError(child.returncode, child.args, stderr=error)
                    case[path] = json.loads(output)
                    if family.startswith('grid'):
                        case[path]['achieved_efficiency'] = math.exp((case[path]['logdet'] - 3*math.log(int(family[4:])) - math.log(4/27))/3)
                except subprocess.TimeoutExpired:
                    case[path] = dict(status='BLOCKED', error='25-minute total experiment budget exhausted')
                    data['status'] = 'BLOCKED'
                except subprocess.CalledProcessError as exc:
                    case[path] = dict(status='FAIL', error=exc.stderr)
                data['elapsed_seconds'] = time.monotonic() - started
                (OUT / 'results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
                if data['status'] == 'BLOCKED':
                    sys.exit(1)
            print(family, seed, case['cold']['status'], case['warm']['status'], flush=True)
    data['status'] = 'PASS' if all(c[p]['status'] == 'PASS' for c in data['cases'] for p in ('cold', 'warm')) else 'FAIL'
    data['load_after'] = load()
    (OUT / 'results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
