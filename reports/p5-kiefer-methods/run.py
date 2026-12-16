"""W24 G2 / P5 / P4 defaults: Kiefer Phi_q multiplicative vs away on 7 frozen non-held-out problems (#1975)."""
from __future__ import annotations
import json, os, platform, statistics, subprocess, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
ROOT, OUT = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
PAIRS = [("K1", -1.0), ("K1", -2.0), ("K2", -1.0), ("K3", -2.0), ("K4", -0.5), ("K4", -1.0), ("K4", -3.0)]
TOLS = [1e-6, 1e-8]


def _problem(name: str):
    import torch
    if name == "K1":
        x = -1.0 + 2.0 * torch.arange(501, dtype=torch.float64) / 500.0
        return torch.stack((torch.ones_like(x), x, x**2, x**3), -1)
    if name == "K2":
        g = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
        x1, x2 = (t.reshape(-1) for t in torch.meshgrid(g, g, indexing="ij"))
        return torch.stack((torch.ones_like(x1), x1, x2, x1**2, x2**2, x1 * x2), -1)
    if name == "K3":
        x = torch.arange(401, dtype=torch.float64) / 400.0
        return torch.stack((torch.ones_like(x), x, x**2), -1)
    return torch.randn((2000, 5), generator=torch.Generator().manual_seed(0), dtype=torch.float64)


def _phi_q(F, w, q: float) -> float:
    import torch
    M = F.T @ (F * w[:, None])
    ev = torch.linalg.eigvalsh(0.5 * (M + M.T))
    return float(ev.pow(q).mean().pow(1.0 / q).item())


def _run_one(F, q: float, tol: float, method_label: str, init_w=None) -> tuple[dict, object]:
    import torch
    from torchoed import kiefer_design
    torch.set_num_threads(1)
    kw = dict(tol=tol)
    if method_label == "away":
        kw["method"] = "away"
    elif method_label == "warm":
        kw["initial_weights"] = init_w
    t0 = time.perf_counter()
    res = kiefer_design(F, q, **kw)
    sec = time.perf_counter() - t0
    w = res["weights"]
    eb = float(res["efficiency_bound"])
    row = dict(status="DONE", seconds=sec, iterations=int(res["iterations"]), efficiency_bound=eb,
               reached_tol=eb >= 1.0 - tol, support_size=int((w > 1e-12).sum().item()), phi_q=_phi_q(F, w, q))
    return row, w


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--triple":
        name, q, tol = sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
        F = _problem(name)
        r_m, _ = _run_one(F, q, tol, "multiplicative")
        r_a, w_a = _run_one(F, q, tol, "away")
        try:
            r_w, _ = _run_one(F, q, tol, "warm", init_w=w_a)
        except Exception as exc:
            r_w = dict(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        print(json.dumps({"multiplicative": r_m, "away": r_a, "warm": r_w}, allow_nan=False))
        return

    import torch
    torch.set_num_threads(1)
    start, budget = time.monotonic(), 1800.0
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    rows, expired = [], False
    for name, q in PAIRS:
        for tol in TOLS:
            rem = budget - (time.monotonic() - start)
            if expired or rem <= 0:
                expired = True
                for m in ("multiplicative", "away", "warm"):
                    rows.append(dict(problem=name, q=q, tol=tol, method=m, status="NOT_RUN"))
                continue
            try:
                p = subprocess.run([sys.executable, __file__, "--triple", name, str(q), str(tol)], capture_output=True, text=True, timeout=rem)
                if p.returncode == 0:
                    data = json.loads(p.stdout)
                    for m in ("multiplicative", "away", "warm"):
                        rows.append(dict(problem=name, q=q, tol=tol, method=m, **data[m]))
                else:
                    for m in ("multiplicative", "away", "warm"):
                        rows.append(dict(problem=name, q=q, tol=tol, method=m, status="ERROR", error=p.stderr.strip()[-200:]))
            except subprocess.TimeoutExpired:
                expired = True
                for m in ("multiplicative", "away", "warm"):
                    rows.append(dict(problem=name, q=q, tol=tol, method=m, status="NOT_RUN"))

    for name, q in PAIRS:
        done = [r for r in rows if (r["problem"], r["q"], r["status"]) == (name, q, "DONE")]
        if done:
            best = max(r["phi_q"] for r in done)
            for r in done:
                r["phi_q_eff"] = r["phi_q"] / best

    total_wall = time.monotonic() - start
    out = dict(library_sha=sha, cpu=f"AMD Ryzen 7 4800H ({platform.processor()})", python=platform.python_version(),
               torch=torch.__version__, threads=1, command=r".venv\Scripts\python.exe reports/p5-kiefer-methods/run.py",
               total_wall_s=total_wall, rows=rows)
    (OUT / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    by_key = {(r["problem"], r["q"], r["tol"], r["method"]): r for r in rows}
    cell = lambda r: f"ERROR ({r['error'].split(':')[0]})" if r["status"] == "ERROR" else ("NOT_RUN" if r["status"] != "DONE" else f"{'Y' if r['reached_tol'] else 'N'} {r['seconds']:.2f}s/{r['iterations']}i/{r['support_size']}s/{r['efficiency_bound']:.6f}/{r['phi_q_eff']:.6f}")
    lines = [
        "# P5 Kiefer Φ_q: `multiplicative` vs `away` vs `warm` (#1975)",
        f"CPU: {out['cpu']} · Python {out['python']} · PyTorch {out['torch']} · threads 1 · SHA `{sha[:8]}` · wall `{total_wall:.2f} s`",
        f"Command: `{out['command']}` · Cell: `tol? sec/iter/supp/bound/eff`",
        "| Pair | tol | `multiplicative` | `away` | `warm` (`away` → `mult`) |",
        "|---|---:|---|---|---|",
    ]
    for name, q in PAIRS:
        for tol in TOLS:
            lines.append(f"| {name} q={q:g} | {tol:.0e} | {cell(by_key[(name,q,tol,'multiplicative')])} | {cell(by_key[(name,q,tol,'away')])} | {cell(by_key[(name,q,tol,'warm')])} |")
    for m in ("multiplicative", "away", "warm"):
        rs = [r for r in rows if r["method"] == m and r["status"] == "DONE"]
        hit = sum(bool(r["reached_tol"]) for r in rs)
        med = statistics.median(r["seconds"] for r in rs) if rs else float("nan")
        lines.append(f"- `{m}`: reached tol in {hit}/14 calls, median seconds {med:.3f} s")
    m_hits = [(r["problem"], r["q"], r["tol"]) for r in rows if r["method"] == "multiplicative" and r.get("reached_tol")]
    away_all = all(by_key[(p, q, t, "away")].get("reached_tol") for p, q, t in m_hits)
    ratios = [by_key[(p, q, t, "away")]["seconds"] / by_key[(p, q, t, "multiplicative")]["seconds"] for p, q in PAIRS for t in TOLS if by_key[(p, q, t, "away")]["status"] == "DONE" and by_key[(p, q, t, "multiplicative")]["status"] == "DONE" and by_key[(p, q, t, "multiplicative")]["seconds"] > 0]
    lines.append(f"- `away` reaches tol in every call where `multiplicative` does: **{'yes' if away_all else 'no'}** ({sum(bool(by_key[(p,q,t,'away')].get('reached_tol')) for p,q,t in m_hits)}/{len(m_hits)}); median `away`/`multiplicative` time ratio: `{statistics.median(ratios):.3f}×`.")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
