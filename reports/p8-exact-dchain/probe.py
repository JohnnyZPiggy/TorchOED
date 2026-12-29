"""Exact rational §244 D-efficiency chain probe for OE input spectra (n_b = n_f <= 3)."""
from fractions import Fraction as F
import importlib.util, json, math, pathlib, platform, subprocess, sys, time, torch
from torchoed.solvers.input_design import _continuum_max_d, _oe_gamma, input_spectrum_refine

_spec = importlib.util.spec_from_file_location("p8_witness", pathlib.Path(__file__).resolve().parents[1] / "p8-exact-witness" / "probe.py")
_wp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wp)
certify_nonneg, p_bits, p_eval, p_mul, p_sub, trim = _wp.certify_nonneg, _wp.p_bits, _wp.p_eval, _wp.p_mul, _wp.p_sub, _wp.trim

def p_add(a, b):
    return trim([(a[i] if i < len(a) else F(0)) + (b[i] if i < len(b) else F(0)) for i in range(max(len(a), len(b)))])

def p_scale(s, a):
    return [] if s == 0 else trim([s * x for x in a])

def cheb_polys(n):
    T = [[F(1)], [F(0), F(1)]]
    for _ in range(2, n + 1): T.append(p_sub(p_mul([F(0), F(2)], T[-1]), T[-2]))
    return T[: n + 1]

def build_D_Q(b_r, f_r):
    nb, nf = len(b_r), len(f_r)
    p, f_full, T = nb + nf, [F(1)] + list(f_r), cheb_polys(nb + nf)
    D = [sum(x * x for x in f_full)]
    for lag in range(1, nf + 1):
        D = p_add(D, p_scale(2 * sum(f_full[m] * f_full[m + lag] for m in range(nf + 1 - lag)), T[lag]))
    H = [[F(0)] * (p + 1) for _ in range(p)]
    for j in range(1, nb + 1):
        for m, v in enumerate(f_full): H[j - 1][j + m] = v
    for l in range(1, nf + 1):
        for m, v in enumerate(b_r, 1): H[nb + l - 1][l + m] = -v
    Q = [[[] for _ in range(p)] for _ in range(p)]
    for i in range(p):
        for k in range(i, p):
            lags = [F(0)] * p
            for a in range(1, p + 1):
                if H[i][a] == 0: continue
                for b_ in range(1, p + 1):
                    if H[k][b_] != 0: lags[abs(a - b_)] += H[i][a] * H[k][b_]
            poly = []
            for lag, val in enumerate(lags):
                if val != 0: poly = p_add(poly, p_scale(val, T[lag]))
            Q[i][k] = Q[k][i] = poly
    return D, Q

def eval_R(D, Q, c):
    d2 = p_eval(D, c) ** 2
    return [[p_eval(q, c) / d2 for q in row] for row in Q]

def mat_inv_det(M):
    n, det = len(M), F(1)
    aug = [list(M[i]) + [F(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        if piv != col: aug[col], aug[piv], det = aug[piv], aug[col], -det
        pv = aug[col][col]
        det *= pv
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][k] - fac * aug[col][k] for k in range(2 * n)]
    return [row[n:] for row in aug], det

def mat_bits(A):
    return max(max(x.numerator.bit_length(), x.denominator.bit_length()) for row in A for x in row)

def run_exact_case(b_s, f_s, cs, ws):
    t0, c0 = time.perf_counter(), time.process_time()
    b_r, f_r = [F(x) for x in b_s], [F(x) for x in f_s]
    p = len(b_r) + len(f_r)
    D, Q = build_D_Q(b_r, f_r)
    Rs = [eval_R(D, Q, c) for c in cs]
    M = [[sum(w * R[i][k] for w, R in zip(ws, Rs)) for k in range(p)] for i in range(p)]
    A, det_M = mat_inv_det(M)
    N = []
    for i in range(p):
        for k in range(p): N = p_add(N, p_scale(A[i][k], Q[i][k]))
    b_t, f_t = torch.tensor([float(x) for x in b_s], dtype=torch.float64), torch.tensor([float(x) for x in f_s], dtype=torch.float64)
    om_t, w_t = torch.tensor([math.acos(float(c)) for c in cs], dtype=torch.float64), torch.tensor([float(w) for w in ws], dtype=torch.float64)
    g_at = _oe_gamma(om_t, b_t, f_t)
    A_f = torch.linalg.inv((g_at.real * w_t[:, None]).T @ g_at.real + (g_at.imag * w_t[:, None]).T @ g_at.imag)
    U_f, D2 = F(float(_continuum_max_d(b_t, f_t, A_f)[0])), p_mul(D, D)
    cands = [("U_f", U_f)] + [(f"U_f*(1+2^-{m})", U_f * (1 + F(1, 1 << m))) for m in (52, 40, 30)]
    trials = {}
    for lbl, U in cands:
        tt0, tc0 = time.perf_counter(), time.process_time()
        v, w_c, st, mb = certify_nonneg(p_sub(p_mul([U], D2), N))
        bnd = F(p) / U
        trials[lbl] = {"U": str(U), "U_float": float(U), "bound": str(bnd), "bound_float": float(bnd),
                       "gap_float": float(1 - bnd), "verdict": v, "witness": None if w_c is None else str(w_c),
                       "steps": st, "sturm_bits": mb, "wall_ms": round((time.perf_counter() - tt0) * 1e3, 3),
                       "cpu_ms": round((time.process_time() - tc0) * 1e3, 3)}
    best = next((lbl for lbl, _ in cands if trials[lbl]["verdict"] == "ACCEPT"), None)
    R_fl = [g.real[:, None] * g.real[None, :] + g.imag[:, None] * g.imag[None, :] for g in g_at]
    o1_R = max(abs(float(Rs[j][i][k]) - float(R_fl[j][i, k])) / max(abs(float(R_fl[j][i, k])), 1e-30)
               for j in range(len(cs)) for i in range(p) for k in range(p))
    ang = (torch.arange(5, dtype=torch.float64) + 0.5) * torch.pi / 5
    gm = _oe_gamma(ang, b_t, f_t)
    d_fl = (gm.conj() * (gm @ A_f.to(gm.dtype))).sum(dim=1).real
    o1_d = max(abs(float(p_eval(N, F(float(c))) / (p_eval(D, F(float(c))) ** 2)) - float(d)) / abs(float(d)) for c, d in zip(ang.cos(), d_fl))
    return {
        "p": p, "atoms": len(cs), "c": [str(c) for c in cs], "c_float": [float(c) for c in cs],
        "w": [str(w) for w in ws], "w_float": [float(w) for w in ws], "D": [str(x) for x in D], "N": [str(x) for x in N],
        "A_bits": mat_bits(A), "N_bits": p_bits(N), "best_label": best,
        "best_U": None if best is None else trials[best]["U"], "best_U_float": None if best is None else trials[best]["U_float"],
        "best_bound": None if best is None else trials[best]["bound"], "best_bound_float": None if best is None else trials[best]["bound_float"],
        "best_gap_float": None if best is None else trials[best]["gap_float"],
        "best_steps": None if best is None else trials[best]["steps"], "best_sturm_bits": None if best is None else trials[best]["sturm_bits"],
        "wall_ms": round((time.perf_counter() - t0) * 1e3, 3), "cpu_ms": round((time.process_time() - c0) * 1e3, 3),
        "o1_R_max_rel_err": o1_R, "o1_d_max_rel_err": o1_d, "trials": trials,
    }, det_M, D, N

def refine_rational(b_s, f_s):
    res = input_spectrum_refine(torch.tensor([float(x) for x in b_s], dtype=torch.float64),
                                torch.tensor([float(x) for x in f_s], dtype=torch.float64))
    cs = [F(math.cos(float(om))) for om in res["omegas"]]
    ws = [F(float(w)) for w in res["weights"][:-1]]
    return cs, ws + [F(1) - sum(ws)]

def main():
    t_all, c_all = time.perf_counter(), time.process_time()
    specs = [("E1", ["1"], ["-0.8"], [F(0.99171283400986843196)], [F(1)]),
             ("E2", ["1", "0.5"], ["-1.5", "0.7"], *refine_rational(["1", "0.5"], ["-1.5", "0.7"])),
             ("E3", ["1", "0.5", "0.2"], ["-1.2", "0.6", "-0.1"], *refine_rational(["1", "0.5", "0.2"], ["-1.2", "0.6", "-0.1"]))]
    cases, dets, polys = {}, {}, {}
    for name, b_s, f_s, cs, ws in specs:
        cases[name], dets[name], D, N = run_exact_case(b_s, f_s, cs, ws)
        polys[name] = (D, N)
    o1_pass = all(c["o1_R_max_rel_err"] <= 1e-12 and c["o1_d_max_rel_err"] <= 1e-10 for c in cases.values())
    c_e1 = F(0.99171283400986843196)
    o2_pass = dets["E1"] == (F(1) - c_e1 * c_e1) / (p_eval(polys["E1"][0], c_e1) ** 4)
    o3 = {}
    for k, ld_star in (("E1", 7.6262666929630773968), ("E2", 17.9466081032323225264355683316)):
        te = math.exp((math.log(dets[k].numerator) - math.log(dets[k].denominator) - ld_star) / cases[k]["p"])
        bf = cases[k]["best_bound_float"]
        o3[k] = {"true_eff": te, "cert_bound": bf, "pass": bf is not None and bf <= te + 1e-14}
    U_rej = F(4) * (F(1) - F(1, 1 << 20))
    v4, w4, st4, mb4 = certify_nonneg(p_sub(p_mul([U_rej], p_mul(polys["E2"][0], polys["E2"][0])), polys["E2"][1]))
    o4 = {"U": str(U_rej), "verdict": v4, "witness": None if w4 is None else str(w4), "steps": st4, "sturm_bits": mb4, "pass": v4 == "REJECT" and w4 is not None}
    all_pass = (o1_pass and o2_pass and o3["E1"]["pass"] and o3["E2"]["pass"] and o4["pass"]
                and all(c["best_gap_float"] is not None and c["best_gap_float"] <= 1e-9 for c in cases.values()))
    out = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "python": sys.version.split()[0], "torch": torch.__version__, "cpu": platform.processor(),
           "wall_s": round(time.perf_counter() - t_all, 4), "cpu_s": round(time.process_time() - c_all, 4),
           "claim_pass": all_pass, "oracles": {"O1_pass": o1_pass, "O2_pass": o2_pass, "O3": o3, "O4": o4}, "cases": cases}
    lines = ["{"] + [f'  "{k}": {json.dumps(v)},' for k, v in list(out.items())[:-1]] + ['  "cases": {'] + [
        f'    "{k}": {json.dumps(v)}' + ("," if i < len(cases) - 1 else "") for i, (k, v) in enumerate(cases.items())] + ["  }", "}"]
    pathlib.Path(__file__).with_name("results.json").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

if __name__ == "__main__":
    main()
