"""Recorded-only #1140 Pyro NMC reuse experiment; run in a separate dev venv."""
import importlib.metadata as md
import itertools
import json
import math
import multiprocessing as mp
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT/'results.json'
DESIGNS = {'D1': [[1., -1.], [1., 1.]],
           'D2': [[1., -1.]]*2+[[1., 1.]]*2,
           'D3': [[1., a, b] for a, b in itertools.product((-1., 1.), repeat=2)]}
EXACT = {'D1': 1.0986122886681098, 'D2': 1.6094379124341003, 'D3': 2.4141568686511503}
GRID = ((100, 10), (1000, 31), (10000, 100))


def save(data):
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def fail(data, verdict, exc):
    data['environment']['verdict'] = verdict
    data['failure'] = dict(type=type(exc).__name__, last_message_line=str(exc).splitlines()[-1] if str(exc) else '')
    save(data)


def experiment():
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    data = json.loads(OUT.read_text(encoding='utf-8'))
    try:
        import pyro
        import pyro.contrib.oed
        from pyro.contrib.oed.eig import nmc_eig
    except Exception as exc:
        fail(data, 'IMPORT_FAIL', exc)
        return
    try:
        from pyro.contrib.oed.glmm import known_covariance_linear_model
    except ImportError:
        known_covariance_linear_model = None
    data['model'] = 'known_covariance_linear_model' if known_covariance_linear_model else 'explicit equivalent Pyro Normal model (helper absent)'
    data['first_call_passed'] = False
    for row in data['rows']:
        X = torch.tensor(DESIGNS[row['design']], dtype=torch.float64)
        p = X.shape[1]
        row['status'] = 'RUNNING'
        save(data)
        try:
            if known_covariance_linear_model:
                model = known_covariance_linear_model(coef_means=torch.zeros(p), coef_sds=torch.ones(p), observation_sd=torch.tensor(1.))
            else:
                def model(design):
                    with pyro.plate_stack('design', design.shape[:-2]):
                        w = pyro.sample('w', pyro.distributions.Normal(torch.zeros(p), torch.ones(p)).to_event(1))
                        return pyro.sample('y', pyro.distributions.Normal((design*w.unsqueeze(-2)).sum(-1), 1.).to_event(1))
            pyro.set_rng_seed(row['seed'])
            tick = time.perf_counter()
            value = nmc_eig(model, X, observation_labels=['y'], target_labels=['w'], N=row['N'], M=row['M'])
            row.update(status='PASS', estimate=float(value), seconds=time.perf_counter()-tick)
            data['first_call_passed'] = True
        except Exception as exc:
            row['status'] = 'CALL_FAIL'
            fail(data, 'CALL_FAIL', exc)
            return
        save(data)
    data['environment']['verdict'] = 'PASS'
    save(data)


def main():
    started = time.monotonic()
    import torch
    torch.set_num_threads(1)
    with urllib.request.urlopen('https://pypi.org/pypi/pyro-ppl/json', timeout=30) as response:
        metadata = json.load(response)
    installed = md.version('pyro-ppl')
    previous = {}
    if OUT.exists():
        previous = json.loads(OUT.read_text(encoding='utf-8'))
    history = previous.get('attempts', [])
    if previous and previous['environment']['pyro_ppl'] != installed:
        history = history+[dict(environment=previous['environment'], failure=previous.get('failure'))]
    cpu = subprocess.check_output(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'], text=True, timeout=20).strip() if sys.platform == 'win32' else platform.processor()
    latest = metadata['info']['version']
    versions = [tuple(map(int, v.split('.'))) for v in metadata['releases'] if len(v.split('.')) == 3 and all(q.isdigit() for q in v.split('.'))]
    previous_minor = max(v for v in versions if v[:2] < tuple(map(int, latest.split('.')[:2])))
    requirements = [r for r in md.requires('pyro-ppl') if 'extra ==' not in r]
    env = dict(python=platform.python_version(), torch=torch.__version__, pyro_ppl=installed, cpu=cpu, threads=1,
               license=metadata['info'].get('license_expression') or metadata['info']['license'],
               latest_release=latest, latest_release_date=min(u['upload_time_iso_8601'] for u in metadata['urls']),
               previous_minor='.'.join(map(str, previous_minor)), installed_dependencies=requirements,
               installed_distributions={d.metadata['Name']: d.version for d in md.distributions()}, verdict='PASS',
               metadata_source='https://pypi.org/pypi/pyro-ppl/json', api_source='https://docs.pyro.ai/en/stable/contrib.oed.html#pyro.contrib.oed.eig.nmc_eig')
    exact = {}
    for name, values in DESIGNS.items():
        X = torch.tensor(values, dtype=torch.float64)
        exact[name] = float(torch.linalg.slogdet(torch.eye(X.shape[1], dtype=X.dtype)+X.T@X).logabsdet/2)
        assert math.isclose(exact[name], EXACT[name], rel_tol=0, abs_tol=1e-12)
    data = dict(environment=env, exact_eig=exact, exact_check='PASS', attempts=history,
                rows=[dict(design=d, N=N, M=M, seed=seed, status='NOT_RUN') for d in DESIGNS for N, M in GRID for seed in range(5)])
    save(data)
    process = mp.Process(target=experiment)
    process.start()
    process.join(max(0., 1790-(time.monotonic()-started)))
    if process.is_alive():
        process.terminate()
        process.join(5)
    data = json.loads(OUT.read_text(encoding='utf-8'))
    for row in data['rows']:
        if row['status'] == 'RUNNING':
            row.update(status='NOT_RUN', reason='30min whole-run budget reached or worker ended without result')
    aggregates = []
    for design in DESIGNS:
        for N, M in GRID:
            rows = [r for r in data['rows'] if (r['design'], r['N'], r['M'], r['status']) == (design, N, M, 'PASS')]
            if len(rows) == 5:
                estimates = [r['estimate'] for r in rows]
                mean, se = statistics.mean(estimates), statistics.stdev(estimates)/math.sqrt(5)
                aggregates.append(dict(design=design, N=N, M=M, mean=mean, mc_se=se, mean_minus_exact=mean-exact[design],
                                       seeds_within_3se=sum(abs(v-exact[design]) <= 3*se for v in estimates), median_seconds=statistics.median(r['seconds'] for r in rows)))
    data.update(aggregates=aggregates, wall_seconds=time.monotonic()-started, worker_exitcode=process.exitcode)
    save(data)
    lines = ['# Pyro nmc_eig reuse facts',
             f"Python {env['python']}; torch {env['torch']}; pyro-ppl {installed}; {cpu}; 1 thread; {data['environment']['verdict']}; exact checks PASS.",
             f"Model: {data.get('model', 'NOT_RUN')}; float64; fixed seeds0–4; completed {sum(r['status']=='PASS' for r in data['rows'])}/45 rows; wall {data['wall_seconds']:.3f}s.",
             '|design|N|M|mean|MC SE|mean - exact|seeds within3SE|median seconds|', '|---|---:|---:|---:|---:|---:|---:|---:|']
    lines += [f"|{r['design']}|{r['N']}|{r['M']}|{r['mean']:.12g}|{r['mc_se']:.12g}|{r['mean_minus_exact']:.12g}|{r['seeds_within_3se']}|{r['median_seconds']:.6f}|" for r in aggregates]
    if 'failure' in data:
        lines.append('Failure: '+json.dumps(data['failure']))
    lines += [f"Reuse facts: {env['license']}; latest {latest}, {env['latest_release_date']}; direct dependency count {len(requirements)} (exact requirements/installed versions in results.json).",
              f"Mean error exceeds 3SE in {sum(abs(r['mean_minus_exact']) > 3*r['mc_se'] for r in aggregates)}/{len(aggregates)} groups; PASS denotes import/call compatibility, not oracle agreement; no tuning.",
              '[PyPI metadata](https://pypi.org/project/pyro-ppl/) · [Pyro NMC API](https://docs.pyro.ai/en/stable/contrib.oed.html#pyro.contrib.oed.eig.nmc_eig).']
    assert len(lines) <= 30
    (ROOT/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
