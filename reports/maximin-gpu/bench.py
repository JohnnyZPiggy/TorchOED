"""Same-host CPU vs CUDA float64 maximin_design (FW vs mirror_prox) benchmark for #1297."""
import datetime, hashlib, json, math, os, pathlib, platform, signal, subprocess, sys, threading, time, traceback
import torch as t

t.set_num_threads(os.cpu_count())
root = pathlib.Path('/content/torchoed1297')
source = '701b504b2f5f2184ca8468195b667b74596cbbf7'
out = pathlib.Path('/content/maximin-gpu-1297-results.json')
started = time.monotonic()
deadline = started + 7200
GRID = [(8, 100), (8, 1000), (32, 100), (32, 1000)]
METHODS = [('frank_wolfe', 2000), ('mirror_prox', 500)]
rows = [
    dict(K=K, m=m, method=meth, device=dev, status='NOT_RUN')
    for K, m in GRID for meth, _ in METHODS for dev in ('cuda', 'cpu')
]
data = dict(
    status='RUNNING', source_sha=source, driver_commit=os.environ['SAE_CANDIDATE_SHA'],
    seed=0, rows=rows,
    device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
    environment=dict(
        python=platform.python_version(), torch=t.__version__, cuda=t.version.cuda,
        threads=t.get_num_threads(),
        cpu=next(l.split(':', 1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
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
    pairs = []
    for K, m in GRID:
        for meth, _ in METHODS:
            rc = next((r for r in rows if (r['K'], r['m'], r['method'], r['device']) == (K, m, meth, 'cuda') and r['status'] == 'PASS'), None)
            rp = next((r for r in rows if (r['K'], r['m'], r['method'], r['device']) == (K, m, meth, 'cpu') and r['status'] == 'PASS'), None)
            if rc and rp:
                pairs.append(dict(
                    K=K, m=m, method=meth,
                    abs_ratio_bound_diff=abs(rc['ratio_bound'] - rp['ratio_bound']),
                    cuda_cpu_speed_ratio=rp['seconds'] / rc['seconds'],
                ))
    data['pair_comparisons'] = pairs
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    tmp = out.with_suffix('.json.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, out)
    side = out.with_suffix('.sha256')
    tmp = side.with_suffix('.sha256.tmp')
    tmp.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(tmp, side)


signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, 7200)
current = None
done_event = threading.Event()
threading.Thread(
    target=lambda: [print(f"[keepalive] {time.monotonic()-started:.0f}s cur={current and (current['K'], current['m'], current['method'], current['device'])}", flush=True)
                    for _ in iter(lambda: done_event.wait(180), True)],
    daemon=True,
).start()
save()
try:
    subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', '-q', 'https://github.com/JohnnyZPiggy/TorchOED.git', str(root)], check=True, timeout=120)
    subprocess.run(['git', 'checkout', '--detach', '-q', source], cwd=root, check=True, timeout=90)
    data['checkout_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    sys.path.insert(0, str(root / 'src'))
    from torchoed import maximin_certificate, maximin_design
    for K, m in GRID:
        gen = t.Generator().manual_seed(0)
        a = t.randn(K, generator=gen, dtype=t.float64)
        b = 0.5 + t.rand(K, generator=gen, dtype=t.float64)
        x = t.linspace(-3, 3, m, dtype=t.float64)
        s = t.sigmoid(a[:, None] + b[:, None] * x)
        F_cpu = (s * (1 - s)).sqrt()[:, :, None] * t.stack((t.ones_like(x), x), -1)
        F_cuda = F_cpu.to('cuda')
        t.cuda.synchronize()
        for meth, max_iter in METHODS:
            for dev in ('cuda', 'cpu'):
                if time.monotonic() >= deadline:
                    raise ScienceTimeout('7200s science budget reached')
                current = next(r for r in rows if (r['K'], r['m'], r['method'], r['device']) == (K, m, meth, dev))
                current.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                save()
                signal.setitimer(signal.ITIMER_REAL, min(900, deadline - time.monotonic()))
                tick = time.perf_counter()
                try:
                    F = F_cuda if dev == 'cuda' else F_cpu
                    if dev == 'cuda':
                        t.cuda.synchronize()
                        t.cuda.reset_peak_memory_stats()
                    tick = time.perf_counter()
                    if meth == 'frank_wolfe':
                        res = maximin_design(F, 'D', tol=0.0, max_iter=max_iter)
                    else:
                        res = maximin_design(F, 'D', method='mirror_prox', delta=0.05, tol=0.0, max_iter=max_iter)
                    if dev == 'cuda':
                        t.cuda.synchronize()
                    elapsed = time.perf_counter() - tick
                    iters = int(res['iterations'])
                    rb = float(res['ratio_bound'])
                    wel = float(res['worst_efficiency_lower'])
                    peak = t.cuda.max_memory_allocated() if dev == 'cuda' else 0
                    cert = maximin_certificate(F_cpu, res['weights'].cpu(), 'D', lam=res['lam'].cpu())
                    cert_rb = float(cert['ratio_bound'])
                    cert_ok = math.isclose(rb, cert_rb, rel_tol=1e-10, abs_tol=0.0)
                    current.update(
                        status='PASS' if cert_ok else 'FAIL',
                        seconds=elapsed,
                        seconds_per_iter=elapsed / iters if iters else 0.0,
                        iterations=iters,
                        reason=str(res['reason']),
                        ratio_bound=rb,
                        worst_efficiency_lower=wel,
                        peak_gpu_bytes=peak,
                        cert_ratio_bound=cert_rb,
                        cert_check='PASS' if cert_ok else 'FAIL',
                    )
                    print(f"[row] K={K} m={m} {meth} {dev}: {elapsed:.3f}s ({elapsed/max(iters,1)*1e3:.3f}ms/it) it={iters} rb={rb:.6f} cert={'PASS' if cert_ok else 'FAIL'}", flush=True)
                except ScienceTimeout:
                    raise
                except Exception as exc:
                    current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error=type(exc).__name__, exception=traceback.format_exc())
                    print(f"[row] K={K} m={m} {meth} {dev}: BLOCKED ({type(exc).__name__}: {exc})", flush=True)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
                    save()
        del F_cpu, F_cuda
        t.cuda.empty_cache()
    data['status'] = 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED', exception=traceback.format_exc())
    if current is not None and current['status'] == 'RUNNING':
        current.update(status='BLOCKED', exception=data['exception'])
finally:
    done_event.set()
    signal.setitimer(signal.ITIMER_REAL, 0)
    data['science_seconds'] = time.monotonic() - started
    save()
    pathlib.Path('/content/maximin-gpu-1297.exit').write_text('0')
