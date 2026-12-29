"""Exact rational Sturm positivity probe for P8 §244(b) continuum max d(omega)."""
from fractions import Fraction as F
import json, math, pathlib, platform, subprocess, sys, time, torch
from torchoed.solvers.input_design import _continuum_max_d, _oe_gamma

D_POLY = [F(41, 25), F(-8, 5)]

def trim(p):
    while p and p[-1] == 0: p.pop()
    return p

def p_eval(p, x):
    v = F(0)
    for c in reversed(p): v = v * x + c
    return v

def p_sub(a, b):
    return trim([(a[i] if i < len(a) else F(0)) - (b[i] if i < len(b) else F(0)) for i in range(max(len(a), len(b)))])

def p_mul(a, b):
    if not a or not b: return []
    r = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): r[i + j] += x * y
    return trim(r)

def p_deriv(p): return trim([p[i] * i for i in range(1, len(p))])
def p_bits(p): return max((max(c.numerator.bit_length(), c.denominator.bit_length()) for c in p), default=0)

def p_divmod(a, b):
    a, b = list(a), trim(list(b))
    q = [F(0)] * max(0, len(a) - len(b) + 1)
    while len(a) >= len(b):
        k, c = len(a) - len(b), a[-1] / b[-1]
        q[k] = c
        for i in range(len(b)): a[k + i] -= c * b[i]
        trim(a)
    return trim(q), a

def p_prim(p):
    p = trim(list(p))
    if not p: return []
    lcm = math.lcm(*(c.denominator for c in p))
    ints = [int(c * lcm) for c in p]
    g = math.gcd(*ints)
    return [F(v // g) for v in ints]

def p_gcd(a, b):
    a, b = p_prim(a), p_prim(b)
    while b: a, b = b, p_prim(p_divmod(a, b)[1])
    return [-c for c in a] if a and a[-1] < 0 else a

def sturm_seq(q):
    s = [p_prim(q), p_prim(p_deriv(q))]
    while s[-1]:
        r = p_divmod(s[-2], s[-1])[1]
        if not r: break
        s.append(p_prim([-c for c in r]))
    return [x for x in s if x]

def sign_var(seq, x):
    sg = [1 if v > 0 else -1 for s in seq if (v := p_eval(s, x)) != 0]
    return sum(a * b < 0 for a, b in zip(sg, sg[1:]))

def certify_nonneg(P, a=F(-1), b=F(1)):
    P, mb = trim(list(P)), p_bits(P)
    if not P: return "ACCEPT", None, 0, 0
    for ep in (a, b):
        if p_eval(P, ep) < 0: return "REJECT", ep, 0, mb
    g = p_gcd(P, p_deriv(P))
    q, _ = p_divmod(P, g)
    mb, exact, steps = max(mb, p_bits(g), p_bits(q)), [], 0
    for ep in (a, b):
        if p_eval(q, ep) == 0: q, _ = p_divmod(q, [-ep, F(1)]); exact.append(ep)
    while True:
        seq = sturm_seq(q)
        mb = max(mb, *(p_bits(s) for s in seq))
        ivs, stk, restarted = [], [(a, b, sign_var(seq, a), sign_var(seq, b))], False
        while stk:
            lo, hi, vlo, vhi = stk.pop()
            if vlo - vhi <= 0: continue
            if vlo - vhi == 1 and not any(lo <= e <= hi for e in exact): ivs.append((lo, hi)); continue
            steps, m = steps + 1, (lo + hi) / 2
            if p_eval(P, m) < 0: return "REJECT", m, steps, mb
            if p_eval(q, m) == 0: exact.append(m); q, _ = p_divmod(q, [-m, F(1)]); restarted = True; break
            vm = sign_var(seq, m); stk.extend([(m, hi, vm, vhi), (lo, m, vlo, vm)])
        if not restarted: break
    pts = sorted([(e, e) for e in exact] + ivs)
    samples = ([(a + b) / 2] if not pts else
               ([(a + pts[0][0]) / 2] if a not in exact and pts[0][0] > a else []) +
               [(r1 + l2) / 2 for (_, r1), (l2, _) in zip(pts, pts[1:])] +
               ([(pts[-1][1] + b) / 2] if b not in exact and pts[-1][1] < b else []))
    for x in samples:
        if p_eval(P, x) < 0: return "REJECT", x, steps, mb
    return "ACCEPT", None, steps, mb

def float_rule_poly(N_f, D_f):
    """Replica of _continuum_max_d L187-211 applied directly to (N, D)."""
    ev = lambda q, x: (x[..., None] ** torch.arange(len(q), dtype=q.dtype)) @ q
    drv = lambda q: q[1:] * torch.arange(1, len(q), dtype=q.dtype)
    prod = lambda a, q: torch.nn.functional.conv1d(a[None, None], q.flip(0)[None, None], padding=len(q) - 1).flatten()
    S = prod(drv(N_f), D_f) - 2 * prod(N_f, drv(D_f))
    while len(S) > 1 and bool(S[-1].abs() <= torch.finfo(S.dtype).eps * S.abs().max()): S = S[:-1]
    roots = N_f.new_empty(0)
    if len(S) > 1:
        deg = len(S) - 1; comp = N_f.new_zeros((deg, deg))
        comp[1:, :-1], comp[:, -1] = torch.eye(deg - 1, dtype=N_f.dtype), -S[:-1] / S[-1]
        cr = torch.linalg.eigvals(comp); roots = cr.real[(cr.imag.abs() <= 1e-8) & (cr.real.abs() <= 1)]
        for _ in range(4):
            tr = roots - ev(S, roots) / ev(drv(S), roots); roots = torch.where(tr.abs() <= 1, tr, roots)
    c = torch.cat((torch.linspace(0, torch.pi, 2048, dtype=N_f.dtype).cos(), roots))
    return float((ev(N_f, c) / ev(D_f, c).square()).max())

def run_case(N, D, U):
    t0, c0 = time.perf_counter(), time.process_time()
    v, w, st, mb = certify_nonneg(p_sub(p_mul([U], p_mul(D, D)), N))
    return {"U": str(U), "U_float": float(U), "verdict": v, "witness": None if w is None else str(w), "steps": st, "max_bits": mb, "wall_ms": round((time.perf_counter() - t0) * 1e3, 3), "cpu_ms": round((time.process_time() - c0) * 1e3, 3)}

def main():
    t_all, c_all = time.perf_counter(), time.process_time()
    b_t, f_t = torch.tensor([1.0], dtype=torch.float64), torch.tensor([-0.8], dtype=torch.float64)
    gc = _oe_gamma(torch.tensor([0.12883041208856227344], dtype=torch.float64), b_t, f_t)
    A_c = torch.linalg.inv(gc.real.T @ gc.real + gc.imag.T @ gc.imag)
    a00, a01, a11 = F(float(A_c[0, 0])), (F(float(A_c[0, 1])) + F(float(A_c[1, 0]))) / 2, F(float(A_c[1, 1]))
    N_c = trim([F(41, 25) * a00 + F(8, 5) * a01 + a11, F(-8, 5) * a00 - 2 * a01])
    e_d = F(1) - F(1, 1 << 30)
    N_d = p_sub(p_mul([F(2)], p_mul(D_POLY, D_POLY)), p_mul([F(128, 25)], p_mul([-e_d, F(1)], [-e_d, F(1)])))
    cases = {"A": (p_mul([F(1, 25)], D_POLY), F(1), float(_continuum_max_d(b_t, f_t, torch.tensor([[0.04, 0.0], [0.0, 0.0]], dtype=torch.float64))[0])),
             "B": ([F(66, 25), F(-8, 5)], F(650), float(_continuum_max_d(b_t, f_t, torch.eye(2, dtype=torch.float64))[0])),
             "C": (N_c, None, float(_continuum_max_d(b_t, f_t, A_c)[0])),
             "D": (N_d, F(2), float_rule_poly(torch.tensor([float(x) for x in N_d], dtype=torch.float64), torch.tensor([float(x) for x in D_POLY], dtype=torch.float64)))}
    rows = {k: {"N": [str(x) for x in N], **{lbl: run_case(N, D_POLY, U) for lbl, U in (([] if ue is None else [("exact", ue)]) + [("U_f", F(uf))] + [(f"U_f*(1+2^-{m})", F(uf) * (1 + F(1, 1 << m))) for m in (52, 40, 30)])}} for k, (N, ue, uf) in cases.items()}
    o1, o2, o3 = run_case(cases["A"][0], D_POLY, F(1) - F(1, 1 << 50)), run_case(cases["B"][0], D_POLY, F(650) - F(1, 1 << 40)), run_case(cases["D"][0], D_POLY, F(2) - F(1, 1 << 70))
    ang = (torch.arange(5, dtype=torch.float64) + 0.5) * torch.pi / 5
    gm = _oe_gamma(ang, b_t, f_t)
    dir_c = (gm.conj() * (gm @ A_c.to(gm.dtype))).sum(dim=1).real
    rel4 = max(abs(float(p_eval(N_c, F(float(c))) / p_eval(D_POLY, F(float(c))) ** 2) - float(d)) / abs(float(d)) for c, d in zip(ang.cos(), dir_c))
    oracles = {"O1_A": rows["A"]["exact"]["verdict"] == "ACCEPT" and o1["verdict"] == "REJECT" and o1["witness"] == "1",
               "O2_B": rows["B"]["exact"]["verdict"] == "ACCEPT" and o2["verdict"] == "REJECT" and o2["witness"] == "1",
               "O3_D": rows["D"]["exact"]["verdict"] == "ACCEPT" and o3["verdict"] == "REJECT" and o3["witness"] == str(e_d),
               "O4_C_max_rel_err": rel4, "O4_C_pass": rel4 <= 1e-12, "O1_reject": o1, "O2_reject": o2, "O3_reject": o3}
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "python": sys.version.split()[0], "torch": torch.__version__, "cpu": platform.processor(),
           "wall_s": round(time.perf_counter() - t_all, 4), "cpu_s": round(time.process_time() - c_all, 4), "D": [str(x) for x in D_POLY], "oracles": oracles, "cases": rows}
    lines = ["{"] + [f'  "{k}": {json.dumps(v)},' for k, v in list(out.items())[:-1]] + ['  "cases": {'] + [
        f'    "{k}": {json.dumps(v)}' + ("," if i < len(rows) - 1 else "") for i, (k, v) in enumerate(rows.items())] + ["  }", "}"]
    pathlib.Path(__file__).with_name("results.json").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
if __name__ == "__main__": main()
