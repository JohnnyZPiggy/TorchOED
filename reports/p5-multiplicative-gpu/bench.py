"""Frozen same-host float64 CPU/CUDA benchmark for approximate_design(method='multiplicative') (#1328)."""
import datetime, hashlib, json, os, pathlib, platform, signal, subprocess, sys, time, traceback
import torch as t

t.set_num_threads(os.cpu_count() or 1)
root = pathlib.Path('/content/torchoed1328')
source = 'c37c6290f1689373035f7ed2106eb461bf44577a'
out = pathlib.Path('/content/p5-multiplicative-results.json')
started = time.monotonic()
deadline = started + 7200.0
PAIRS = (('D', 'multiplicative'), ('A', 'multiplicative'), ('I', 'multiplicative'), ('D', 'away'))
rows = [
    dict(m=m, seed=seed, criterion=c, method=method, device=device, status='NOT_RUN')
    for m in (10_000, 100_000, 1_000_000)
    for seed in range(3)
    for c, method in PAIRS
    for device in ('cuda', 'cpu')
]
cpu_model = next(
    (l.split(':', 1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
    platform.processor(),
)
data = dict(
    status='RUNNING',
    source_sha=source,
    driver_commit=os.environ.get('SAE_CANDIDATE_SHA', ''),
    rows=rows,
    device_observed=json.loads(os.environ.get('SAE_DEVICE_OBSERVED', '{}')),
    environment=dict(
        python=platform.python_version(),
        torch=t.__version__,
        cuda=t.version.cuda,
        threads=t.get_num_threads(),
        cpu=cpu_model,
    ),
)


class RowTimeout(TimeoutError):
    pass


class ScienceTimeout(TimeoutError):
    pass


def timeout(*_):
    if time.monotonic() >= deadline:
        raise ScienceTimeout('7200s science budget reached')
    raise RowTimeout('900s row budget reached')


def save():
    passed = {(r['m'], r['seed'], r['criterion'], r['method'], r['device']): r for r in rows if r['status'] == 'PASS'}
    dev_cmp, meth_cmp = [], []
    for m in (10_000, 100_000, 1_000_000):
        for seed in range(3):
            for c, method in PAIRS:
                rc, rp = passed.get((m, seed, c, method, 'cuda')), passed.get((m, seed, c, method, 'cpu'))
                if rc and rp:
                    dev_cmp.append(dict(
                        m=m, seed=seed, criterion=c, method=method,
                        abs_certificate_diff=abs(rc['efficiency_bound'] - rp['efficiency_bound']),
                        rel_value_diff=abs(rc['value'] - rp['value']) / max(abs(rp['value']), 1e-30),
                        cpu_over_cuda_speed=rp['seconds'] / max(rc['seconds'], 1e-12),
                    ))
            for device in ('cuda', 'cpu'):
                rm, ra = passed.get((m, seed, 'D', 'multiplicative', device)), passed.get((m, seed, 'D', 'away', device))
                if rm and ra:
                    meth_cmp.append(dict(
                        m=m, seed=seed, device=device,
                        rel_d_value_diff=abs(rm['value'] - ra['value']) / max(abs(ra['value']), 1e-30),
                        abs_certificate_diff=abs(rm['efficiency_bound'] - ra['efficiency_bound']),
                        away_over_mult_speed=ra['seconds'] / max(rm['seconds'], 1e-12),
                    ))
    data.update(device_agreements=dev_cmp, method_agreements=meth_cmp)
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    tmp = out.with_suffix('.json.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, out)
    sidecar = out.with_suffix('.sha256')
    stmp = sidecar.with_suffix('.sha256.tmp')
    stmp.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(stmp, sidecar)


signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, 7200.0)
current = None
save()
try:
    if not root.exists():
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', '-q', 'https://github.com/JohnnyZPiggy/TorchOED.git', str(root)], check=True, timeout=120)
    subprocess.run(['git', 'checkout', '--detach', '-q', source], cwd=root, check=True, timeout=90)
    data['checkout_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    sys.path.insert(0, str(root / 'src'))
    from torchoed import approximate_design
    for m in (10_000, 100_000, 1_000_000):
        for seed in range(3):
            F = t.randn(m, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
            cuda_F = F.to('cuda')
            t.cuda.synchronize()
            for criterion, method in PAIRS:
                for device in ('cuda', 'cpu'):
                    if time.monotonic() >= deadline:
                        raise ScienceTimeout('7200s science budget reached')
                    current = next(r for r in rows if (r['m'], r['seed'], r['criterion'], r['method'], r['device']) == (m, seed, criterion, method, device))
                    current.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                    save()
                    signal.setitimer(signal.ITIMER_REAL, min(900.0, max(1.0, deadline - time.monotonic())))
                    tick = time.perf_counter()
                    try:
                        if device == 'cuda':
                            t.cuda.synchronize()
                            t.cuda.reset_peak_memory_stats()
                        tick = time.perf_counter()
                        result = approximate_design(cuda_F if device == 'cuda' else F, criterion, tol=1e-6, method=method)
                        if device == 'cuda':
                            t.cuda.synchronize()
                        elapsed = time.perf_counter() - tick
                        bound = float(result['efficiency_bound'])
                        current.update(
                            status='PASS',
                            seconds=elapsed,
                            iterations=int(result['iterations']),
                            reason='converged' if bound >= 1.0 - 1e-6 else 'max_iter',
                            efficiency_bound=bound,
                            value=float(result['value']),
                            returned_keys=sorted(result.keys()),
                            peak_gpu_bytes=int(t.cuda.max_memory_allocated()) if device == 'cuda' else 0,
                        )
                    except ScienceTimeout:
                        raise
                    except Exception as exc:
                        current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error=type(exc).__name__, exception=traceback.format_exc())
                    finally:
                        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
                        save()
            del cuda_F, F
            t.cuda.empty_cache()
    data['status'] = 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED', exception=traceback.format_exc())
    if current is not None and current['status'] == 'RUNNING':
        current.update(status='BLOCKED', exception=data['exception'])
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    data['science_seconds'] = time.monotonic() - started
    save()
    pathlib.Path('/content/p5-mult-driver.exit').write_text('0')
