"""Gate §333 scenario inactivity certificate for maximin A (#2354)."""
from __future__ import annotations
import hashlib, json, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO, OUT = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
sys.path[:0] = [str(REPO), str(REPO / "src")]
from benchmarks.s1.cases import load_case
from torchoed import maximin_design
import torchoed.solvers.interior_point as ip

MARGIN, CHUNK = 1.0 - 1e-12, 20000
_sha = lambda p: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
def _eval_333(F, w, lam, U, b):
    K, m, p = F.shape
    nz = w > 0; wnz = w[nz]; lam, U, b = lam.double(), U.double(), b.double(); eta = lam / U
    Ms, Minvs = torch.empty((K, p, p), dtype=torch.float64), torch.empty((K, p, p), dtype=torch.float64)
    ts, hbars, eigs0 = torch.empty(K, dtype=torch.float64), torch.empty(K, dtype=torch.float64), torch.empty(K, dtype=torch.float64)
    S_vec = torch.zeros(m, dtype=torch.float64)
    for k in range(K):
        Fk = F[k]; Mk = (Fk[nz].T * wnz) @ Fk[nz]
        Ms[k], Minvs[k] = Mk, torch.linalg.inv(Mk)
        eigs0[k], ts[k], hbars[k] = torch.linalg.eigvalsh(Mk)[0], Minvs[k].trace(), Fk.square().sum(1).max()
        for c in range(0, m, CHUNK):
            S_vec[c:c + CHUNK] += eta[k] * (Fk[c:c + CHUNK] @ Minvs[k]).square().sum(1)
    C, S, T = float((lam * ts / U).sum()), float(S_vec.max()), float((ts / (b * U)).max())
    Bl = C * C / S; G = max(T - Bl, 0.0); E = float(T * lam.sum() - 2.0 * C + S); sE = max(E, 0.0) ** 0.5
    top3 = [int(j) for j in torch.argsort(lam, descending=True)[:min(3, K)] if float(eta[j]) > 0.0]
    r = len(top3); Fn = F[top3][:, nz] if r else F[:0, nz]; Gram = torch.zeros((r, r), dtype=torch.float64)
    for i in range(r):
        for j in range(i, r): Gram[i, j] = Gram[j, i] = ((Fn[i] * Fn[j]).sum(1).square() * wnz).sum()
    def _res(k, refs, cc):
        ebar = Ms[k] - sum(cc[t] * Ms[j] for t, j in enumerate(refs)); mx = 0.0
        for c in range(0, m, CHUNK):
            fk = F[k, c:c + CHUNK]; H = fk[:, :, None] * fk[:, None, :]
            for t, j in enumerate(refs): fj = F[j, c:c + CHUNK]; H = H - cc[t] * (fj[:, :, None] * fj[:, None, :])
            mx = max(mx, float((H - ebar).flatten(1).norm(dim=1).max()))
        return mx
    Rs, ch = torch.full((K,), float("inf"), dtype=torch.float64), ["none"] * K
    for k in range(K):
        if float(eta[k]) > 0.0:
            v = float((hbars[k] ** 3 / eta[k]).sqrt()) * sE
            if v < float(Rs[k]): Rs[k], ch[k] = v, "R1"
        for t, j in enumerate(top3):
            if float(Gram[t, t]) <= 0.0: continue
            cj = torch.tensor([float(((F[k, nz] * Fn[t]).sum(1).square() * wnz).sum()) / float(Gram[t, t])], dtype=torch.float64)
            v = abs(float(cj[0])) * float((hbars[j] ** 3 / eta[j]).sqrt()) * sE + _res(k, [j], cj)
            if v < float(Rs[k]): Rs[k], ch[k] = v, f"R2({j})"
        if r:
            rhs = torch.stack([((F[k, nz] * Fn[i]).sum(1).square() * wnz).sum() for i in range(r)])
            cc = torch.linalg.lstsq(Gram, rhs).solution
            cn = float(torch.stack([cc[i].square() * hbars[top3[i]] ** 3 / eta[top3[i]] for i in range(r)]).sum().sqrt())
            v = cn * sE + _res(k, top3, cc)
            if v < float(Rs[k]): Rs[k], ch[k] = v, "R3"
    cert, eye, min_rel = torch.zeros(K, dtype=torch.bool), torch.eye(p, dtype=torch.float64), float("inf")
    for k in range(K):
        rk = float(Rs[k]); sh = float(eigs0[k]) - rk; min_rel = min(min_rel, sh / float(eigs0[k]))
        tk = min(float(T * U[k]), float(torch.linalg.inv(Ms[k] - rk * eye).trace())) if sh > 0.0 else float(T * U[k])
        cert[k] = (tk / float(b[k] * U[k])) < Bl * MARGIN
    am, lm = torch.zeros(m, dtype=torch.float64), torch.zeros(m, dtype=torch.float64)
    aa, la = torch.zeros(m, dtype=torch.float64), torch.zeros(m, dtype=torch.float64)
    for k in range(K):
        Fk, inv_bU = F[k], 1.0 / float(b[k] * U[k])
        for c in range(0, m, CHUNK):
            Fc = Fk[c:c + CHUNK]; Y = Fc @ Minvs[k]; ac, lc = Y.square().sum(1) * inv_bU, (Y * Fc).sum(1)
            am[c:c + CHUNK] = torch.maximum(am[c:c + CHUNK], ac); lm[c:c + CHUNK] = torch.maximum(lm[c:c + CHUNK], lc)
            if not bool(cert[k]): aa[c:c + CHUNK] = torch.maximum(aa[c:c + CHUNK], ac); la[c:c + CHUNK] = torch.maximum(la[c:c + CHUNK], lc)
    rhs = (Bl ** 0.5) * MARGIN
    m332 = (am.sqrt() + (G * lm).sqrt()) < rhs
    mres = ((aa.sqrt() + (G * la).sqrt()) < rhs) if not bool(cert.all()) else torch.ones(m, dtype=torch.bool)
    return dict(E=E, Bl=Bl, T=T, G=G, cert=cert, ch=ch, min_rel=min_rel, s332=int(m332.sum()), sres=int(mres.sum()), mres=mres)
def _run_s1():
    out, orig = [], ip._maximin_screen_lev
    for name, case in (("S1-M1_A", "S1-M1"), ("S1-M2_A", "S1-M2")):
        F, cap = load_case(case), {}
        def wrap(sens, values, local, bounds, lam, lev):
            cap.update(local=local.clone(), bounds=bounds.clone(), lam=lam.clone())
            return orig(sens, values, local, bounds, lam, lev)
        ip._maximin_screen_lev = wrap; tw, tc = time.perf_counter(), time.process_time()
        try: sol = maximin_design(F, "A", method="interior", screen=True)
        finally: ip._maximin_screen_lev = orig
        ev = _eval_333(F, sol["weights"], cap["lam"], cap["local"], cap["bounds"])
        ci = [k for k in range(F.shape[0]) if bool(ev["cert"][k])]
        r = dict(name=name, K=int(F.shape[0]), m=int(F.shape[1]), p=int(F.shape[2]), reason=sol["reason"],
                 ratio_bound_certified=float(sol["ratio_bound_certified"]), wall_s=time.perf_counter() - tw,
                 cpu_s=time.process_time() - tc, E=ev["E"], Bl=ev["Bl"], T=ev["T"], certified_count=len(ci),
                 winning_choices={str(k): ev["ch"][k] for k in ci}, min_rel_eig=ev["min_rel"],
                 screened_332=ev["s332"], screened_restricted_332=ev["sres"], solver_screened=int(sol["screened"]))
        out.append(r); print(f"S1 {name}: cert={len(ci)}/{r['K']} 332={ev['s332']} res={ev['sres']} eig={ev['min_rel']:.3f} wall={r['wall_s']:.2f}s", flush=True)
    return out
def _run_random():
    gen = torch.Generator().manual_seed(2333)
    combos = [(K, p, m) for K in (3, 5, 10) for p in (2, 3) for m in (30, 60, 120)]
    specs = [combos[i] for i in range(18) for _ in range(4 if i < 6 else 3)]
    rows, cv, sv = [], 0, 0
    for K, p, m in specs:
        g = torch.randn((m, p), generator=gen, dtype=torch.float64); n = torch.randn((K, m, p), generator=gen, dtype=torch.float64)
        F = g[None] * torch.exp(torch.empty((K, p), dtype=torch.float64).uniform_(-1, 1, generator=gen))[:, None] + 0.3 * n
        Astar = torch.tensor([float(torch.linalg.inv((F[k].T * maximin_design(F[k:k+1], "A", method="interior", screen=False)["weights"]) @ F[k]).trace()) for k in range(K)], dtype=torch.float64)
        sol = maximin_design(F, "A", method="interior", screen=False)
        wstar, lam, b = sol["weights"], sol["lam"] / sol["lam"].sum(), torch.ones(K, dtype=torch.float64)
        ts = torch.tensor([float(torch.linalg.inv((F[k].T * wstar) @ F[k]).trace()) for k in range(K)], dtype=torch.float64)
        ratios = ts / Astar; Js = float(ratios.max()); near, si = ratios >= Js * (1 - 1e-6), ratios < Js * (1 - 1e-3)
        for eps in (1e-2, 1e-3, 1e-4):
            ev = _eval_333(F, (1 - eps) * wstar + eps / m, lam, Astar, b)
            cv += int((ev["cert"] & near).sum()); sv += int((ev["mres"] & (wstar > 1e-7)).sum())
            rows.append(dict(K=K, eps=eps, cert=int(ev["cert"].sum()), si=int(si.sum()), csi=int((ev["cert"] & si).sum()), s332=ev["s332"], sres=ev["sres"], min_rel=ev["min_rel"]))
    by = {f"K{K}_e{eps:.0e}": (lambda sub, s_si, s_csi: dict(K=K, eps=eps, n=len(sub), cert=sum(r["cert"] for r in sub), si=s_si, csi=s_csi,
          frac=(s_csi / s_si if s_si else 0.0), s332=sum(r["s332"] for r in sub), sres=sum(r["sres"] for r in sub), min_rel=min(r["min_rel"] for r in sub)))(
          [r for r in rows if r["K"] == K and r["eps"] == eps], sum(r["si"] for r in rows if r["K"] == K and r["eps"] == eps), sum(r["csi"] for r in rows if r["K"] == K and r["eps"] == eps))
          for K in (3, 5, 10) for eps in (1e-2, 1e-3, 1e-4)}
    e4 = [r for r in rows if r["eps"] == 1e-4]; s4, c4 = sum(r["si"] for r in e4), sum(r["csi"] for r in e4)
    return dict(n_instances=len(specs), seed=2333, normalizer_routine="maximin_design(F[k:k+1], 'A', method='interior', screen=False)",
                p1_cert_violations=cv, p1_screen_violations=sv, p4_cert_strict_inact=c4, p4_strict_inact=s4, p4_frac=(c4 / s4 if s4 else 0.0), by_k_eps=by)


def _write_summary(data):
    m2, rnd = {r["name"]: r for r in data["s1"]}["S1-M2_A"], data["random"]
    p1, p2 = rnd["p1_cert_violations"] == 0 and rnd["p1_screen_violations"] == 0, m2["certified_count"] >= 1
    p3, p4 = (m2["screened_332"] > 0 and m2["screened_restricted_332"] >= 1.2 * m2["screened_332"]), rnd["p4_frac"] >= 0.25
    data["predictions"] = dict(P1=p1, P2=p2, P3=p3, P4=p4); rp = OUT / "results.json"
    rp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    rat = m2["screened_restricted_332"] / m2["screened_332"] if m2["screened_332"] else 0.0
    nxt = "Proceed to an `src` task integrating §333." if (p2 and p3) else "Do NOT start an `src` task for §333: P2 and P3 did not both hit on S1-M2 A; investigate tighter outer bounds (e.g. QCQP in #2342)."
    L = ["# Summary — §333 Scenario Inactivity Certificate (#2354)", "",
         f"- **Git SHA:** `{data['git_sha']}` | `src/` and `tests/` equal `main` at branch point (`8d6218b0`).",
         f"- **Env:** {data['env']['cpu_model']} | Python {data['env']['python']} | torch {data['env']['torch']} | threads={data['env']['num_threads']}",
         f"- **Command:** `{data['cmd']}` | wall={data['wall_s']:.2f} s | CPU={data['cpu_s']:.2f} s",
         f"- **Frozen check:** `{data['frozen_check']}` (exit {data['frozen_check_exit']})", f"- **Normalizer:** `{rnd['normalizer_routine']}`", "",
         "## Pre-registered predictions",
         f"- **P1:** → **{'HIT' if p1 else 'MISS'}** (cert_viol={rnd['p1_cert_violations']}, scr_viol={rnd['p1_screen_violations']})",
         f"- **P2:** → **{'HIT' if p2 else 'MISS'}** ({m2['certified_count']}/{m2['K']})",
         f"- **P3:** → **{'HIT' if p3 else 'MISS'}** ({m2['screened_restricted_332']}/{m2['screened_332']} = {rat:.3f}×)",
         f"- **P4:** → **{'HIT' if p4 else 'MISS'}** ({rnd['p4_cert_strict_inact']}/{rnd['p4_strict_inact']} = {100*rnd['p4_frac']:.2f}%)", "",
         "## S1 results", "| Case | K | m | E | C²/S | T | cert | §332 | res §332 | min rel λ_min | reason | wall (s) | cpu (s) | choices |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    L += [f"| {r['name']} | {r['K']} | {r['m']} | {r['E']:.3e} | {r['Bl']:.6f} | {r['T']:.6f} | {r['certified_count']} | {r['screened_332']} | {r['screened_restricted_332']} | {r['min_rel_eig']:.3f} | {r['reason']} | {r['wall_s']:.2f} | {r['cpu_s']:.2f} | `{r['winning_choices']}` |" for r in data["s1"]]
    L += ["", "## Random instances by (K, ε)", "| K | ε | n | cert | strict inact | cert∩inact | frac | §332 | res §332 | min rel λ_min |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {v['K']} | {v['eps']:.0e} | {v['n']} | {v['cert']} | {v['si']} | {v['csi']} | {100*v['frac']:.1f}% | {v['s332']} | {v['sres']} | {v['min_rel']:.3f} |" for v in rnd["by_k_eps"].values()]
    L += ["", "## Next change to try", f"- {nxt}", "", "## LF SHA-256", f"- `run.py`: `{_sha(OUT / 'run.py')}`", f"- `results.json`: `{_sha(rp)}`", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


def main():
    torch.set_num_threads(1); tw, tc = time.perf_counter(), time.process_time()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    pr = subprocess.run([sys.executable, str(REPO / "benchmarks/s1/cases.py"), "--check"], cwd=REPO, text=True, capture_output=True)
    cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True).strip().splitlines()[0]
    data = dict(git_sha=sha, cmd=" ".join(sys.argv), env=dict(cpu_model=cpu, python=platform.python_version(), torch=torch.__version__, num_threads=torch.get_num_threads()),
                frozen_check_exit=pr.returncode, frozen_check=(pr.stdout + pr.stderr).strip(), s1=_run_s1(), random=_run_random(),
                wall_s=time.perf_counter() - tw, cpu_s=time.process_time() - tc)
    _write_summary(data); print("DONE PREDS:", data["predictions"], f"wall={data['wall_s']:.2f}s cpu={data['cpu_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
