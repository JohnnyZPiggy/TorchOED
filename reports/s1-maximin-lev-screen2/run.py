"""Gate §332 lazy leverage screening S1 before/after measurement (#2346)."""
from __future__ import annotations
import hashlib, importlib.util, json, platform, subprocess, sys, time
from pathlib import Path
import torch
REPO_ROOT = Path(__file__).resolve().parents[2]
MODE = sys.argv[1] if len(sys.argv) > 1 else "head"
SRC_OVERRIDE = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_OVERRIDE)):
    if _p not in sys.path: sys.path.insert(0, _p)
from benchmarks.s1.cases import load_case
from torchoed import maximin_design
import torchoed.solvers.interior_point as ip
_sp = importlib.util.spec_from_file_location("s332_run", REPO_ROOT / "reports/s1-maximin-lev-screen/run.py")
_s332 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_s332)
OUT_DIR = Path(__file__).resolve().parent
def _sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _run_case(name: str, case: str, crit: str, mode: str) -> dict:
    F = load_case(case); K, m, p = int(F.shape[0]), int(F.shape[1]), int(F.shape[2])
    B = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64).expand(K, 2, 2).contiguous().clone() if crit == "I" else None
    lev_counts: list[int] = []
    orig = getattr(ip, "_maximin_screen_lev", None)
    if orig is not None and mode in ("main", "head"):
        def wrap(sens, values, local, bounds, lam, lev):
            if callable(lev):
                c = 0
                def c_lev(idx):
                    nonlocal c; c += int(idx.numel()); return lev(idx)
                mask = orig(sens, values, local, bounds, lam, c_lev)
                lev_counts.append(c); return mask
            lev_counts.append(int(lev.shape[1])); return orig(sens, values, local, bounds, lam, lev)
        ip._maximin_screen_lev = wrap
    t0_w, t0_c = time.perf_counter(), time.process_time()
    try:
        sol = maximin_design(F, crit, B=B, method="interior", screen=True)
    finally:
        if orig is not None:
            ip._maximin_screen_lev = orig
    return {
        "name": name, "case": case, "criterion": crit, "m": m, "K": K, "p": p,
        "wall_s": time.perf_counter() - t0_w, "cpu_s": time.process_time() - t0_c,
        "reason": sol["reason"], "ratio_bound_certified": float(sol["ratio_bound_certified"]),
        "worst_efficiency_lower": float(sol["worst_efficiency_lower"]),
        "iterations": int(sol["iterations"]), "screened": int(sol["screened"]),
        "lev_candidates_per_round": lev_counts, "lev_candidates_total": sum(lev_counts),
    }


def _write_summary(data: dict) -> None:
    pm, mm, hm = ({r["name"]: r for r in data[k]["cases"]} for k in ("pre", "main", "head"))
    p1 = all(hm[k]["screened"] == mm[k]["screened"] and abs(hm[k]["ratio_bound_certified"] - mm[k]["ratio_bound_certified"]) <= 1e-12 for k in ("S1-M1_I", "S1-M2_A"))
    lev_ratio = hm["S1-M2_A"]["lev_candidates_total"] / max(mm["S1-M2_A"]["lev_candidates_total"], 1)
    wall_ratio = hm["S1-M2_A"]["wall_s"] / pm["S1-M2_A"]["wall_s"]
    p2, p3 = lev_ratio <= 0.20, wall_ratio <= 1.01
    data["predictions"] = {"P1": p1, "P2": p2, "P3": p3}
    data["s1_m2_a_lev_ratio"], data["s1_m2_a_wall_head_over_pre"] = lev_ratio, wall_ratio
    rp = OUT_DIR / "results.json"
    rp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    h, m0, p0 = data["head"], data["main"], data["pre"]
    lines = [
        "# Pre-registered Predictions — §332 Lazy Leverage Screening on S1 (#2346)", "",
        f"- **P1:** head `screened` equals main `screened` on both cases, and `ratio_bound_certified` equal to 1e-12. → **{'HIT' if p1 else 'MISS'}**",
        f"- **P2:** on S1-M2 A, ℓ is computed for ≤ 20 % of the candidates main computes it for. → **{'HIT' if p2 else 'MISS'}** ({hm['S1-M2_A']['lev_candidates_total']}/{mm['S1-M2_A']['lev_candidates_total']} = {100*lev_ratio:.2f} %)",
        f"- **P3:** S1-M2 A wall head / `f2d098ee` ≤ 1.01. → **{'HIT' if p3 else 'MISS'}** ({hm['S1-M2_A']['wall_s']:.3f} / {pm['S1-M2_A']['wall_s']:.3f} = {wall_ratio:.3f}×)", "",
        "## Environment", f"- CPU: {h['env']['cpu_model']} | Python {h['env']['python']} | torch {h['env']['torch']} | threads={h['env']['num_threads']}",
        f"- Pre SHA: `{p0['git_sha']}` | Main SHA: `{m0['git_sha']}` | Head SHA: `{h['git_sha']}`",
        f"- Frozen check: `{h['frozen_check']}` (exit {h['frozen_check_exit']})", "",
        "## Results", "| Case | Mode | wall (s) | CPU (s) | iters | screened | ℓ computed | ratio_bound_certified | reason |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for k in ("S1-M1_I", "S1-M2_A"):
        for mode, r in (("pre", pm[k]), ("main", mm[k]), ("head", hm[k])):
            lc = str(r["lev_candidates_total"]) if mode != "pre" else "—"
            lines.append(f"| {k} | {mode} | {r['wall_s']:.3f} | {r['cpu_s']:.3f} | {r['iterations']} | {r['screened']} | {lc} | {r['ratio_bound_certified']:.12f} | {r['reason']} |")
    lines += ["", "## Next change to try",
              "- Restrict §332 (b) to non-certified-inactive scenarios once [Math] #2342 Q1 supplies a non-vacuous inactivity certificate.", "",
              "## Report file LF SHA-256",
              f"- `run.py`: `{_sha256_lf(OUT_DIR / 'run.py')}`",
              f"- `results.json`: `{_sha256_lf(rp)}`", ""]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    torch.set_num_threads(1); rp = OUT_DIR / "results.json"
    data = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    if MODE == "summary":
        _write_summary(data); print("Wrote summary.md; PREDS:", data["predictions"]); return
    maximin_design(load_case("S1-M1"), "A", method="interior", screen=True)
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks/s1/cases.py"), "--check"], cwd=REPO_ROOT, text=True, capture_output=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=(SRC_OVERRIDE.parent if SRC_OVERRIDE != REPO_ROOT / "src" else REPO_ROOT), text=True).strip()
    cases = [_run_case("S1-M1_I", "S1-M1", "I", MODE), _run_case("S1-M2_A", "S1-M2", "A", MODE)]
    data[MODE] = {"git_sha": sha, "cmd": " ".join(sys.argv), "env": {"cpu_model": _s332._s327._cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "num_threads": torch.get_num_threads()},
                  "frozen_check_exit": proc.returncode, "frozen_check": (proc.stdout + proc.stderr).strip(), "cases": cases}
    rp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in cases: print(MODE, r["name"], f"wall={r['wall_s']:.2f}s cpu={r['cpu_s']:.2f}s screened={r['screened']} lev={r['lev_candidates_total']}", flush=True)

if __name__ == "__main__": main()
