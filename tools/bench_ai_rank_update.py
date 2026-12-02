"""Issue #802: one frozen A/I pair move, not a solver or trajectory benchmark."""
import json
import os
import platform
import statistics
import subprocess
import sys
import time

os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import torch as t
t.set_num_threads(1)


def dense(F, weights, C):
    L = t.linalg.cholesky(F.mT @ (weights[:, None] * F))
    W = t.linalg.solve_triangular(L.mT, F, upper=True, left=False)
    V = t.linalg.solve_triangular(L, C, upper=False)
    Gt = W @ V
    return L, Gt.square().sum(1), V.square().sum()


def update(F, B, state, receiver, donor, alpha):
    H, R, s, tau = state
    for u, delta in ((F[receiver], alpha), (F[donor], -alpha)):
        v = H @ u
        k = delta / (1 + delta * (u @ v))
        a, b, gamma = R @ u, R @ (B @ v), v @ B @ v
        H, R = H - k * t.outer(v, v), R - k * t.outer(a, v)
        s, tau = s - 2*k*a*b + k*k*gamma*a.square(), tau - k*gamma
    return H, R, s, tau


if __name__ == '__main__':
    m, seed = map(int, sys.argv[1:])
    tick = time.perf_counter()
    oracle = m == 4 and seed == 0
    if oracle:
        F = t.tensor([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=t.float64)
    else:
        X=2*t.rand(m,3,generator=t.Generator().manual_seed(seed),dtype=t.float64)-1
        x,y,z=X.unbind(1)
        F=t.stack((t.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
    w = F.new_full((m,), 1/m)
    generation_seconds = time.perf_counter() - tick
    output = dict(m=m, seed=seed, source_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  python=platform.python_version(), torch=t.__version__, threads=t.get_num_threads(),
                  input_generation_seconds=generation_seconds, criteria={}, status='PASS')
    for criterion in ('A', 'I'):
        tick = time.perf_counter()
        B = t.eye(F.shape[1], dtype=F.dtype) if criterion == 'A' else (t.diag(F.new_tensor([2, 3])) if oracle else F.mT @ F / m)
        C = t.linalg.cholesky(B)
        L, s, tau = dense(F, w, C)
        H = t.cholesky_inverse(L)
        initial = H, F @ H, s, tau
        receiver, donor = (2, 0) if oracle else (int(s.argmax()), int(s.argmin()))
        alpha = w[donor] / 2
        moved = w.clone()
        moved[receiver] += alpha
        moved[donor] -= alpha
        initialization_seconds = time.perf_counter() - tick
        old = lambda: dense(F, moved, C)
        new = lambda: update(F, B, initial, receiver, donor, alpha)
        for _ in range(2):
            old(); new()
        samples = dict(old=[], new=[])
        for _ in range(5):
            for name, call in ([('new', new), ('old', old)] if seed % 2 else [('old', old), ('new', new)]):
                tick = time.perf_counter()
                result = call()
                samples[name].append(time.perf_counter() - tick)
                del result  # Release each output outside timers, before the next method.
        # H/R are accuracy-only additions to the fresh dense reference, outside timers.
        reference_L, reference_s, reference_tau = dense(F, moved, C)
        reference_H = t.cholesky_inverse(reference_L)
        reference = reference_H, F @ reference_H, reference_s, reference_tau
        candidate = new()
        pairs = list(zip(('H', 'R', 's', 'tau'), candidate, reference))
        pairs.append(('beta', candidate[3]/candidate[2].max(), reference_tau/reference_s.max()))
        if oracle:
            expected_H = F.new_tensor([[56, -8], [-8, 48]]) / 41
            expected_s = F.new_tensor([3200, 2368, 3904, 7232] if criterion == 'A' else [6464, 7040, 9408, 17600]) / 1681
            pairs += [('initial_M', L @ L.mT, .75*t.eye(2, dtype=F.dtype)),
                      ('initial_H', H, (4/3)*t.eye(2, dtype=F.dtype)),
                      ('initial_s', s, F.new_tensor([16,16,32,32] if criterion == 'A' else [32,48,80,80])/9),
                      ('initial_tau', tau, F.new_tensor(8/3 if criterion == 'A' else 20/3)),
                      ('oracle_M', reference_L @ reference_L.mT, F.new_tensor([[.75,.125],[.125,.875]])),
                      ('oracle_H', candidate[0], expected_H), ('oracle_R', candidate[1], F @ expected_H),
                      ('oracle_s', candidate[2], expected_s),
                      ('oracle_tau', candidate[3], F.new_tensor(104/41 if criterion == 'A' else 256/41)),
                      ('oracle_beta', pairs[-1][1], F.new_tensor(533/904 if criterion == 'A' else 164/275))]
        errors, failures = {}, []
        for name, actual, expected in pairs:
            errors[name] = dict(max_absolute=float((actual-expected).abs().max()),
                                relative_max_norm=float((actual-expected).abs().max()/expected.abs().max()))
            try:
                t.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
            except AssertionError as exc:
                failures.append(name+': '+str(exc))
        status = 'FAIL' if failures else 'PASS'
        output['criteria'][criterion] = dict(status=status, failures=failures, errors=errors,
            initialization_seconds=initialization_seconds, receiver=receiver, donor=donor, alpha=float(alpha),
            old_seconds=samples['old'], new_seconds=samples['new'],
            ratio_old_over_new=statistics.median(samples['old'])/statistics.median(samples['new']),
            dense_bound=float(pairs[4][2]), updated_bound=float(pairs[4][1]), oracle=oracle)
        if failures: output['status'] = 'FAIL'
    print(json.dumps(output, allow_nan=False))
