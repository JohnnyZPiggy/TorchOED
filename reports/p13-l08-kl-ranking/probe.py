"""P13 / L08 research probe: outward-rounded KL ranking/abstention certificate on P13-C3."""
from __future__ import annotations
import json, math, platform, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mpmath as mp
from mpmath import iv
import numpy as np, scipy, scipy.optimize, torch
from benchmarks.p13.cases import cases as p13_cases
from torchoed.criteria.decision import robust_evsi, worst_case_risk
from torchoed.solvers.kl_risk import _kl_rule

mp.mp.prec = iv.prec = 200
R0_GATE_V = mp.mpf("0.175020649308524784609591359365907556625891228167670575823051")
FROZEN = {0.02: {"d0": (0.059843, 0.059843), "d1": (0.117224, 0.117224), "d2": (0.154987, 0.154987)},
          0.05: {"d0": (0.078842, 0.078842), "d1": (0.179742, 0.179742), "d2": (0.209288, 0.209288)}}


def lo_mp(x): return mp.make_mpf(x._mpi_[0])
def hi_mp(x): return mp.make_mpf(x._mpi_[1])
def iv_pair(x) -> dict:
    a, b = lo_mp(x), hi_mp(x)
    return {"lo": mp.nstr(a, 25), "hi": mp.nstr(b, 25), "lo_f": float(a), "hi_f": float(b)}


def iv_norm(vals: list[float]) -> list:
    vs = [iv.mpf(max(0.0, float(v))) for v in vals]
    s = sum(vs, iv.mpf(0))
    return [v / s for v in vs]


def iv_kl(q_iv: list, p_iv: list):
    return sum((qk * iv.log(qk / pk) for qk, pk in zip(q_iv, p_iv) if hi_mp(qk) > 0), iv.mpf(0))


def iv_risk(z_rows: list[list[float]], P_iv: list[list], L_iv: list[list]) -> list:
    z_iv, K, Y, J = [iv_norm(row) for row in z_rows], len(P_iv), len(P_iv[0]), len(L_iv)
    return [sum((P_iv[k][y] * sum((z_iv[y][a] * L_iv[a][k] for a in range(J)), iv.mpf(0))
                 for y in range(Y)), iv.mpf(0)) for k in range(K)]


def iv_D(r_iv: list, p_iv: list, rho_iv, lam_f: float):
    lam, m_s = iv.mpf(lam_f), iv.mpf(max(float(hi_mp(rk)) for rk in r_iv))
    return lam * rho_iv + m_s + lam * iv.log(sum((pk * iv.exp((rk - m_s) / lam) for pk, rk in zip(p_iv, r_iv)), iv.mpf(0)))


def refine_lam(r_iv: list, p_iv: list, rho_iv, lam0: float) -> tuple[float, object]:
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = math.log(max(lam0, 1e-12)) - 4.0, math.log(max(lam0, 1e-12)) + 4.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = hi_mp(iv_D(r_iv, p_iv, rho_iv, math.exp(c))), hi_mp(iv_D(r_iv, p_iv, rho_iv, math.exp(d)))
    for _ in range(90):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a); fc = hi_mp(iv_D(r_iv, p_iv, rho_iv, math.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a); fd = hi_mp(iv_D(r_iv, p_iv, rho_iv, math.exp(d)))
    lam_best = math.exp(0.5 * (a + b))
    return lam_best, iv_D(r_iv, p_iv, rho_iv, lam_best)


def iv_B(pi_iv: list, P_iv: list[list], L_iv: list[list]):
    K, Y, J, tot = len(P_iv), len(P_iv[0]), len(L_iv), iv.mpf(0)
    for y in range(Y):
        vals = [sum((pi_iv[k] * P_iv[k][y] * L_iv[a][k] for k in range(K)), iv.mpf(0)) for a in range(J)]
        tot += iv.mpf([min(lo_mp(v) for v in vals), min(hi_mp(v) for v in vals)])
    return tot


def certify_lower(pi_cand: list[float], p_iv: list, P_iv: list[list], L_iv: list[list], rho_iv):
    q_iv, rep = iv_norm(pi_cand), False
    kl = iv_kl(q_iv, p_iv)
    if hi_mp(kl) > lo_mp(rho_iv):
        rep, t_iv = True, iv.mpf(lo_mp(rho_iv) / hi_mp(kl))
        q_iv = [pk + t_iv * (qk - pk) for pk, qk in zip(p_iv, q_iv)]
        kl = iv_kl(q_iv, p_iv)
    return bool(hi_mp(kl) <= lo_mp(rho_iv)), rep, kl, iv_B(q_iv, P_iv, L_iv)


def solve_candidates(prior: torch.Tensor, P: torch.Tensor, loss: torch.Tensor, rho: float):
    J, Q = loss.shape[0], P[:, P.amax(dim=0) > 0.0]
    best = {"hi": float("inf"), "lo": -float("inf"), "z": None, "pi_lo": None, "lam": 1.0, "src": "", "pi_src": ""}
    def lam_root(r_t: torch.Tensor) -> float:
        m_v, pos = r_t.max(), prior > 0.0
        r_p, lp, lo, hi, u = r_t[pos] - m_v, prior[pos].log(), -60.0, 60.0, 0.0
        for _ in range(200):
            lq = torch.log_softmax(lp + r_p * math.exp(-u), dim=0)
            q = lq.exp()
            kl = float(torch.where(q > 0, q * (lq - lp), 0.0).sum())
            lo, hi = (u, hi) if kl > rho else (lo, u)
            if hi - lo <= 1e-14 or abs(kl - rho) <= 1e-15: break
            u = 0.5 * (lo + hi)
        return math.exp(u)
    def cb(z: torch.Tensor, pi: torch.Tensor, src: str = "kl_rule") -> bool:
        r_t = ((z @ loss) * Q.T).sum(dim=0)
        wc = worst_case_risk(r_t, prior, ambiguity="kl", radius=rho)
        if float(wc["value"]) < best["hi"]:
            best.update({"hi": float(wc["value"]), "z": z.clone(), "lam": lam_root(r_t), "src": src})
        for q, qs in ((wc["prior"], f"{src}:wc_prior"), (pi, f"{src}:pi")):
            lv = float((loss @ (q[:, None] * P)).amin(dim=0).sum())
            if lv > best["lo"]: best.update({"lo": lv, "pi_lo": q.clone(), "pi_src": qs})
        return best["hi"] - best["lo"] <= 1e-12
    nom = torch.nn.functional.one_hot((loss @ (prior[:, None] * Q)).argmin(dim=0), J).to(prior)
    if not cb(nom, prior, "nominal"): _kl_rule(prior, Q, loss, rho, cb)
    return best


def scipy_v(prior: torch.Tensor, P: torch.Tensor, loss: torch.Tensor, rho: float) -> float:
    p, Pn, Ln = prior.numpy(), P.numpy(), loss.numpy()
    Y, J = Pn.shape[1], Ln.shape[0]
    def obj(x):
        z, lam = x[:Y * J].reshape(Y, J), float(x[-1])
        r = ((z @ Ln) * Pn.T).sum(axis=0); m = float(r.max())
        return lam * rho + m + lam * float(np.log(np.sum(p * np.exp((r - m) / lam))))
    cons = [{"type": "eq", "fun": lambda x, y=y: float(x[y * J:(y + 1) * J].sum() - 1.0)} for y in range(Y)]
    res = scipy.optimize.minimize(obj, np.concatenate([np.full(Y * J, 1.0 / J), [0.2]]), method="SLSQP",
                                  bounds=[(0.0, 1.0)] * (Y * J) + [(1e-6, 100.0)], constraints=cons, options={"ftol": 1e-15, "maxiter": 1000})
    return float(res.fun)


def cert(prior, P, loss, rho, p_iv, P_iv, L_iv, rho_iv):
    cand = solve_candidates(prior, P, loss, rho)
    r_iv = iv_risk(cand["z"].tolist(), P_iv, L_iv)
    lam_opt, D_iv = refine_lam(r_iv, p_iv, rho_iv, cand["lam"])
    ok, rep, _, B_iv = certify_lower(cand["pi_lo"].tolist(), p_iv, P_iv, L_iv, rho_iv)
    assert ok
    return {"lo_hi": iv.mpf([lo_mp(B_iv), hi_mp(D_iv)]), "lam_root": cand["lam"], "lam_opt": lam_opt,
            "src_z": cand["src"], "src_pi": cand["pi_src"], "repaired": rep, "r_iv": r_iv}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    r0 = cert(torch.tensor([0.6, 0.4], dtype=torch.float64), torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64),
              torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64), 0.05, [iv.mpf(3) / 5, iv.mpf(2) / 5],
              [[iv.mpf(4) / 5, iv.mpf(1) / 5], [iv.mpf(1) / 10, iv.mpf(9) / 10]],
              [[iv.mpf(0), iv.mpf(1)], [iv.mpf(1), iv.mpf(0)]], iv.mpf(1) / 20)["lo_hi"]
    o1_pass = bool(lo_mp(r0) <= R0_GATE_V <= hi_mp(r0) and (hi_mp(r0) - lo_mp(r0)) <= mp.mpf("1e-12"))

    _, _, prior, utility, tests, costs = [c for c in p13_cases() if c[0] == "P13-C3"][0]
    loss = utility.amax(dim=0, keepdim=True) - utility
    p_iv, L_iv = iv_norm(prior.tolist()), [[iv.mpf(float(v)) for v in row] for row in loss.tolist()]
    P_no, P_no_iv, c_iv = prior.new_ones((prior.shape[0], 1)), [[iv.mpf(1)] for _ in range(prior.shape[0])], [iv.mpf(float(v)) for v in costs.tolist()]
    c3_out, f1_out, o2_ok, o3_max_dist = {}, None, True, 0.0
    for rho in (0.02, 0.05):
        rho_iv, lib = iv.mpf(rho), robust_evsi(prior, tests, utility, ambiguity="kl", radius=rho)
        no_c = cert(prior, P_no, loss, rho, p_iv, P_no_iv, L_iv, rho_iv)
        d_certs, v_ivs = {}, {}
        for i, P_d in enumerate(tests):
            dn, P_iv = f"d{i}", [iv_norm(row) for row in P_d.tolist()]
            dc = cert(prior, P_d, loss, rho, p_iv, P_iv, L_iv, rho_iv)
            v_ivs[dn], v_sc = dc["lo_hi"], scipy_v(prior, P_d, loss, rho)
            gross_iv = iv.mpf([lo_mp(no_c["lo_hi"]) - hi_mp(v_ivs[dn]), hi_mp(no_c["lo_hi"]) - lo_mp(v_ivs[dn])])
            net_iv = gross_iv - c_iv[i]
            l_lo, l_hi = float(lib["gross_lower"][i]), float(lib["gross_upper"][i])
            o2_hit = bool(float(lo_mp(gross_iv)) - (l_hi - l_lo) - 1e-9 <= 0.5 * (l_lo + l_hi) <= float(hi_mp(gross_iv)) + (l_hi - l_lo) + 1e-9)
            dist = max(0.0, float(lo_mp(v_ivs[dn])) - v_sc, v_sc - float(hi_mp(v_ivs[dn])))
            o2_ok, o3_max_dist = o2_ok and o2_hit, max(o3_max_dist, dist)
            d_certs[dn] = {"V": iv_pair(v_ivs[dn]), "gross": iv_pair(gross_iv), "net": iv_pair(net_iv),
                           "lam_opt": dc["lam_opt"], "src_z": dc["src_z"], "src_pi": dc["src_pi"], "repaired": dc["repaired"],
                           "live_float_gross": [l_lo, l_hi], "frozen_summary_gross": list(FROZEN[rho][dn]),
                           "o2_pass": o2_hit, "scipy_V": v_sc, "scipy_dist": dist}
            if rho == 0.05 and dn == "d1":
                r_iv, lam_r = dc["r_iv"], dc["lam_root"]
                m_s = iv.mpf(max(float(hi_mp(rk)) for rk in r_iv))
                w_lo = [pk * iv.exp((rk - m_s) / iv.mpf(0.5 * lam_r)) for pk, rk in zip(p_iv, r_iv)]
                q_out = [wk / sum(w_lo, iv.mpf(0)) for wk in w_lo]
                kl_out = iv_kl(q_out, p_iv)
                pi_rep = [pk + iv.mpf(lo_mp(rho_iv) / hi_mp(kl_out)) * (qk - pk) for pk, qk in zip(p_iv, q_out)]
                kl_rep, B_rep = iv_kl(pi_rep, p_iv), iv_B(pi_rep, P_iv, L_iv)
                w_hi = [pk * iv.exp((rk - m_s) / iv.mpf(2.0 * lam_r)) for pk, rk in zip(p_iv, r_iv)]
                q_in = [wk / sum(w_hi, iv.mpf(0)) for wk in w_hi]
                qr_in, D_in = sum((qk * rk for qk, rk in zip(q_in, r_iv)), iv.mpf(0)), iv_D(r_iv, p_iv, rho_iv, 2.0 * lam_r)
                f1_out = {"lam_root": lam_r, "V_cert": iv_pair(v_ivs[dn]), "half_lam_kl": iv_pair(kl_out),
                          "half_lam_rejected": bool(hi_mp(kl_out) > lo_mp(rho_iv)), "repaired_kl": iv_pair(kl_rep),
                          "repaired_accepted": bool(hi_mp(kl_rep) <= lo_mp(rho_iv)), "repaired_B": iv_pair(B_rep),
                          "double_lam_qr": iv_pair(qr_in), "double_lam_D": iv_pair(D_in),
                          "qr_fails_upper": bool(hi_mp(qr_in) < lo_mp(v_ivs[dn])), "D_valid_upper": bool(lo_mp(D_in) >= lo_mp(v_ivs[dn]))}
        pairs = {f"d{i}_vs_d{j}": (f"d{i} > d{j}" if hi_mp(v_ivs[f"d{i}"]) - lo_mp(v_ivs[f"d{j}"]) < lo_mp(c_iv[j] - c_iv[i])
                                   else f"d{j} > d{i}" if hi_mp(v_ivs[f"d{j}"]) - lo_mp(v_ivs[f"d{i}"]) < lo_mp(c_iv[i] - c_iv[j]) else "UNRESOLVED")
                 for i in range(3) for j in range(i + 1, 3)}
        acq = [f"d{i}" for i in range(3) if lo_mp(no_c["lo_hi"]) - hi_mp(v_ivs[f"d{i}"]) - hi_mp(c_iv[i]) > 0]
        abstain = all(hi_mp(no_c["lo_hi"]) - lo_mp(v_ivs[f"d{i}"]) - lo_mp(c_iv[i]) < 0 for i in range(3))
        v_no_sc = scipy_v(prior, P_no, loss, rho)
        o3_max_dist = max(o3_max_dist, max(0.0, float(lo_mp(no_c["lo_hi"])) - v_no_sc, v_no_sc - float(hi_mp(no_c["lo_hi"]))))
        c3_out[str(rho)] = {"V_no": iv_pair(no_c["lo_hi"]), "scipy_V_no": v_no_sc, "designs": d_certs,
                            "pairwise": pairs, "acquire": acq, "abstain": abstain}

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    host = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version.split()[0],
            "torch": torch.__version__, "mpmath": mp.__version__, "scipy": scipy.__version__}
    out = {"git_sha": sha, "host": host, "wall_sec": round(time.perf_counter() - t0, 4),
           "cpu_sec": round(time.process_time() - c0, 4),
           "R0": {"V": iv_pair(r0), "width": float(hi_mp(r0) - lo_mp(r0)), "o1_pass": o1_pass},
           "C3": c3_out, "F1": f1_out, "oracles": {"O1": o1_pass, "O2": o2_ok, "O3_max_dist": o3_max_dist, "O3": o3_max_dist <= 1e-12}}
    lines = ["{", f'  "git_sha": {json.dumps(sha)},', f'  "host": {json.dumps(host)},',
             f'  "wall_sec": {out["wall_sec"]},', f'  "cpu_sec": {out["cpu_sec"]},',
             f'  "R0": {json.dumps(out["R0"])},', f'  "C3": {json.dumps(out["C3"])},',
             f'  "F1": {json.dumps(out["F1"])},', f'  "oracles": {json.dumps(out["oracles"])}', "}"]
    Path(__file__).with_name("results.json").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done wall={out['wall_sec']}s cpu={out['cpu_sec']}s oracles={out['oracles']}")


if __name__ == "__main__":
    main()
