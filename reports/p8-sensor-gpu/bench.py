"""Same-host float64 CPU/CUDA benchmark for sensor_placement at n=10^6, m<=2000 + dense small check (#1417)."""
import datetime, hashlib, json, math, os, pathlib, platform, signal, subprocess, sys, threading, time, traceback
import torch as t

t.set_num_threads(os.cpu_count() or 1)
root = pathlib.Path('/content/torchoed1417')
source = 'bd91273f9760b095f83f4c2d02be9c08e2e1fde9'
out = pathlib.Path('/content/p8-sensor-gpu-1417-results.json')
started = time.monotonic()
ROW_CAP = 1800
SCIENCE_CAP = 5400
deadline = started + SCIENCE_CAP
CHUNK_COLS = 50_000
N_LARGE = 1_000_000
TOL = 1e-6
MAX_ITER = 20_000

rows = [
    dict(n=N_LARGE, m=500, k=50, seed=0, device='cuda', status='NOT_RUN'),
    dict(n=N_LARGE, m=500, k=50, seed=0, device='cpu', status='NOT_RUN'),
    dict(n=N_LARGE, m=500, k=50, seed=1, device='cuda', status='NOT_RUN'),
    dict(n=N_LARGE, m=1000, k=100, seed=0, device='cuda', status='NOT_RUN'),
    dict(n=N_LARGE, m=1000, k=100, seed=0, device='cpu', status='NOT_RUN'),
    dict(n=N_LARGE, m=1000, k=100, seed=1, device='cuda', status='NOT_RUN'),
    dict(n=N_LARGE, m=2000, k=200, seed=0, device='cuda', status='NOT_RUN'),
    dict(n=N_LARGE, m=2000, k=200, seed=1, device='cuda', status='NOT_RUN'),
    dict(n=N_LARGE, m=2000, k=200, seed=0, device='cpu', status='NOT_RUN'),
]

cpu_model = next(
    (l.split(':', 1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
    platform.processor(),
)
data = dict(
    status='RUNNING',
    source_sha=source,
    driver_commit=os.environ.get('SAE_CANDIDATE_SHA', ''),
    n_large=N_LARGE,
    chunk_cols=CHUNK_COLS,
    sigma=1.0,
    tol=TOL,
    max_iter=MAX_ITER,
    row_cap_seconds=ROW_CAP,
    science_cap_seconds=SCIENCE_CAP,
    k_agreement_mode='bitwise_shared_from_cuda_with_separate_cpu_k_form_timing',
    dense_small_check=dict(n=4000, m=200, k=20, seed=0, device='cuda', status='NOT_RUN'),
    rows=rows,
    device_agreements=[],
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
        raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
    raise RowTimeout(f'{ROW_CAP}s row budget reached')


def save():
    passed = {(r['m'], r['seed'], r['device']): r for r in rows if r['status'] == 'PASS'}
    agreements = []
    for m in (500, 1000, 2000):
        rc = passed.get((m, 0, 'cuda'))
        rp = passed.get((m, 0, 'cpu'))
        if rc and rp:
            agreements.append(dict(
                m=m, seed=0, k_shared='bitwise_shared_from_cuda',
                abs_value_diff=abs(rc['value'] - rp['value']),
                rel_value_diff=abs(rc['value'] - rp['value']) / max(abs(rp['value']), 1e-30),
                cuda_gap=rc['gap'],
                cpu_gap=rp['gap'],
                cpu_over_cuda_k_form=rp['k_form_seconds'] / max(rc['k_form_seconds'], 1e-12),
                cpu_over_cuda_solve=rp['solve_seconds'] / max(rc['solve_seconds'], 1e-12),
            ))
    data['device_agreements'] = agreements
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    tmp = out.with_suffix('.json.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, out)
    side = out.with_suffix('.sha256')
    stmp = side.with_suffix('.sha256.tmp')
    stmp.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(stmp, side)


def form_K_chunked(m, n, seed, device):
    gen = t.Generator(device=device).manual_seed(seed)
    scale = 1.0 / math.sqrt(n)
    K = t.zeros((m, m), dtype=t.float64, device=device)
    if device == 'cuda':
        t.cuda.synchronize()
    t0 = time.perf_counter()
    done = 0
    while done < n:
        c = min(CHUNK_COLS, n - done)
        Gc = t.randn((m, c), generator=gen, dtype=t.float64, device=device) * scale
        K.addmm_(Gc, Gc.T)
        del Gc
        done += c
    K = 0.5 * (K + K.T)
    if device == 'cuda':
        t.cuda.synchronize()
    return K, time.perf_counter() - t0


signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, float(SCIENCE_CAP))
current = None
done_event = threading.Event()
threading.Thread(
    target=lambda: [print(f"[keepalive] {time.monotonic()-started:.0f}s cur={current and (current.get('m'), current.get('seed'), current.get('device'))}", flush=True)
                    for _ in iter(lambda: done_event.wait(180), True)],
    daemon=True,
).start()
save()


def run_dense_check(sensor_placement):
    global current
    dc = data['dense_small_check']
    current = dc
    dc.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    signal.setitimer(signal.ITIMER_REAL, min(float(ROW_CAP), max(1.0, deadline - time.monotonic())))
    try:
        n, m, k, seed = 4000, 200, 20, 0
        gen = t.Generator(device='cuda').manual_seed(seed)
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        G = t.randn((m, n), generator=gen, dtype=t.float64, device='cuda') * (1.0 / math.sqrt(n))
        K = 0.5 * (G @ G.T + (G @ G.T).T)
        t.cuda.synchronize()
        k_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        res = sensor_placement(K, k, tol=TOL, max_iter=MAX_ITER)
        t.cuda.synchronize()
        solve_sec = time.perf_counter() - t1

        w = res['weights']
        # Dense n x n log det(I_n + G^T D_w G)
        M_dense = t.eye(n, dtype=t.float64, device='cuda') + G.T @ (w.unsqueeze(1) * G)
        dense_val = float(t.linalg.slogdet(M_dense).logabsdet)
        del M_dense
        rel_err = abs(float(res['value']) - dense_val) / max(abs(dense_val), 1e-30)

        # 100 seeded random top-k indicator vectors
        rgen = t.Generator(device='cuda').manual_seed(1417)
        I_m = t.eye(m, dtype=t.float64, device='cuda')
        max_rand_psi = float('-inf')
        violations = 0
        upper = float(res['value']) + float(res['gap'])
        for _ in range(100):
            idx = t.randperm(m, generator=rgen, device='cuda')[:k]
            wr = t.zeros(m, dtype=t.float64, device='cuda')
            wr[idx] = 1.0
            sr = wr.sqrt()
            psi_r = float(t.linalg.slogdet(I_m + sr.unsqueeze(1) * K * sr.unsqueeze(0)).logabsdet)
            if psi_r > max_rand_psi:
                max_rand_psi = psi_r
            if psi_r > upper + 1e-12:
                violations += 1
        t.cuda.synchronize()
        peak = int(t.cuda.max_memory_allocated())
        ok = (rel_err <= 1e-8) and (violations == 0)
        dc.update(
            status='PASS' if ok else 'FAIL',
            k_form_seconds=k_sec,
            solve_seconds=solve_sec,
            iterations=int(res['iterations']),
            value=float(res['value']),
            gap=float(res['gap']),
            upper=upper,
            reason=str(res['reason']),
            dense_logdet=dense_val,
            abs_dense_diff=abs(float(res['value']) - dense_val),
            rel_dense_diff=rel_err,
            random_topk_trials=100,
            random_topk_max_psi=max_rand_psi,
            random_topk_margin=upper - max_rand_psi,
            random_topk_violations=violations,
            peak_gpu_bytes=peak,
        )
        print(f"[dense] val={res['value']:.10f} dense={dense_val:.10f} rel={rel_err:.3e} upper={upper:.6f} max_rand={max_rand_psi:.6f} viol={violations} peak={peak/1e6:.1f}MB", flush=True)
        del G, K, w, I_m
        t.cuda.empty_cache()
    except Exception as exc:
        dc.update(status='BLOCKED', error=type(exc).__name__, exception=traceback.format_exc())
        print(f"[dense] BLOCKED {type(exc).__name__}: {exc}", flush=True)
        if isinstance(exc, ScienceTimeout):
            raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
        save()


def run_large_row(sensor_placement, m, seed, device, shared_K_cpu=None):
    global current
    if time.monotonic() >= deadline:
        raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
    row = next(r for r in rows if (r['m'], r['seed'], r['device']) == (m, seed, device))
    current = row
    row.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    signal.setitimer(signal.ITIMER_REAL, min(float(ROW_CAP), max(1.0, deadline - time.monotonic())))
    K_out = None
    try:
        if device == 'cuda':
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
        K_formed, k_sec = form_K_chunked(m, N_LARGE, seed, device)
        if device == 'cpu' and shared_K_cpu is not None:
            K_solve = shared_K_cpu
            del K_formed
            row['k_shared'] = 'bitwise_shared_from_cuda'
        else:
            K_solve = K_formed
            row['k_shared'] = 'native_device'
        if device == 'cuda':
            t.cuda.synchronize()
        t1 = time.perf_counter()
        res = sensor_placement(K_solve, m // 10, tol=TOL, max_iter=MAX_ITER)
        if device == 'cuda':
            t.cuda.synchronize()
        solve_sec = time.perf_counter() - t1
        peak = int(t.cuda.max_memory_allocated()) if device == 'cuda' else 0
        row.update(
            status='PASS',
            k_form_seconds=k_sec,
            solve_seconds=solve_sec,
            iterations=int(res['iterations']),
            value=float(res['value']),
            gap=float(res['gap']),
            reason=str(res['reason']),
            peak_gpu_bytes=peak,
        )
        print(f"[row] n={N_LARGE} m={m} s={seed} {device}: k_form={k_sec:.3f}s solve={solve_sec:.3f}s it={res['iterations']} val={res['value']:.6f} gap={res['gap']:.3e} reason={res['reason']} peak={peak/1e6:.1f}MB", flush=True)
        if device == 'cuda' and seed == 0:
            K_out = K_solve.cpu()
        del K_solve
        if device == 'cuda':
            t.cuda.empty_cache()
        return K_out
    except ScienceTimeout:
        row.update(status='BLOCKED', error='ScienceTimeout')
        print(f"[row] n={N_LARGE} m={m} s={seed} {device}: BLOCKED ScienceTimeout", flush=True)
        raise
    except Exception as exc:
        row.update(status='BLOCKED', error=type(exc).__name__, exception=traceback.format_exc())
        print(f"[row] n={N_LARGE} m={m} s={seed} {device}: BLOCKED {type(exc).__name__}: {exc}", flush=True)
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
        save()


try:
    if not root.exists():
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', '-q', 'https://github.com/JohnnyZPiggy/TorchOED.git', str(root)], check=True, timeout=120)
    subprocess.run(['git', 'checkout', '--detach', '-q', source], cwd=root, check=True, timeout=90)
    data['checkout_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    sys.path.insert(0, str(root / 'src'))
    from torchoed import sensor_placement

    run_dense_check(sensor_placement)

    for m in (500, 1000):
        K_cpu_shared = run_large_row(sensor_placement, m, 0, 'cuda')
        run_large_row(sensor_placement, m, 0, 'cpu', shared_K_cpu=K_cpu_shared)
        del K_cpu_shared
        run_large_row(sensor_placement, m, 1, 'cuda')

    K2000_cpu_shared = run_large_row(sensor_placement, 2000, 0, 'cuda')
    run_large_row(sensor_placement, 2000, 1, 'cuda')
    rem = deadline - time.monotonic()
    if rem >= 1200.0 and K2000_cpu_shared is not None:
        run_large_row(sensor_placement, 2000, 0, 'cpu', shared_K_cpu=K2000_cpu_shared)
    else:
        print(f"[skip] m=2000 cpu seed=0 left NOT_RUN (remaining={rem:.1f}s)", flush=True)
    del K2000_cpu_shared

    all_required_pass = (
        data['dense_small_check']['status'] == 'PASS'
        and all(r['status'] == 'PASS' for r in rows if not (r['m'] == 2000 and r['device'] == 'cpu'))
    )
    data['status'] = 'PASS' if all_required_pass else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED', exception=traceback.format_exc())
    if current is not None and current.get('status') == 'RUNNING':
        current.update(status='BLOCKED', exception=data['exception'])
finally:
    done_event.set()
    signal.setitimer(signal.ITIMER_REAL, 0)
    data['science_seconds'] = time.monotonic() - started
    save()
    pathlib.Path('/content/p8-sensor-gpu-1417.exit').write_text('0')
