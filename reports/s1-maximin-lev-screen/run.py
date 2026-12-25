"""Gate §332 κ-free leverage screening S1 before/after measurement (#2339)."""
from __future__ import annotations

import hashlib, importlib.util, json, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
MODE = sys.argv[1] if len(sys.argv) > 1 else "head"
SRC_OVERRIDE = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_OVERRIDE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.s1.cases import load_case
from torchoed import maximin_design
import torchoed.certificates.robust as rob

_spec = importlib.util.spec_from_file_location("s327_run", REPO_ROOT / "reports/s1-maximin-centred-screen/run.py")
_s327 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s327)
OUT_DIR = Path(__file__).resolve().parent


def _sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _run_case(name: str, case: str, crit: str, mode: str) -> dict:
    F = load_case(case); K, m, p = int(F.shape[0]), int(F.shape[1]), int(F.shape[2])
    B = torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64).expand(K, 2, 2).contiguous().clone() if crit == "I" else None
    rounds, min_ratio = [], None
    if mode == "head" and hasattr(rob, "_maximin_screen_lev"):
        orig_lev = rob._maximin_screen_lev
        def wrap_lev(sens, values, local, bounds, lam, lev):
            nonlocal min_ratio
            mask = orig_lev(sens, values, local, bounds, lam, lev)
            C, S, T = (lam * values / local).sum(), ((lam / local)[:, None] * sens).sum(0).max(), (values / (bounds * local)).max()
            Bl = C * C / S; G = (T - Bl).clamp_min(0.0)
            stat = (sens / (bounds * local)[:, None]).amax(0).sqrt() + (G * lev.amax(0)).sqrt()
            min_ratio = float((stat / Bl.sqrt()).min().item()); rounds.append(int(mask.sum().item())); return mask
        rob._maximin_screen_lev = wrap_lev
    t0_w, t0_c = time.perf_counter(), time.process_time()
    try:
        sol = maximin_design(F, crit, B=B, method="interior", screen=True)
    finally:
        if mode == "head" and hasattr(rob, "_maximin_screen_lev"):
            rob._maximin_screen_lev = orig_lev
    return {
        "name": name, "case": case, "criterion": crit, "m": m, "K": K, "p": p,
        "wall_s": time.perf_counter() - t0_w, "cpu_s": time.process_time() - t0_c,
        "reason": sol["reason"], "ratio_bound_certified": float(sol["ratio_bound_certified"]),
        "worst_efficiency_lower": float(sol["worst_efficiency_lower"]),
        "iterations": int(sol["iterations"]), "screened": int(sol["screened"]),
        "screened_332_per_round": rounds, "screened_332_total": sum(rounds),
        "final_min_stat_over_sqrt_Bl": min_ratio,
    }


def _write_summary(data: dict) -> None:
    b, h = data["base"], data["head"]
    bm, hm = {r["name"]: r for r in b["cases"]}, {r["name"]: r for r in h["cases"]}
    bm2, hm2 = bm["S1-M2_A"], hm["S1-M2_A"]
    p1, p2 = hm2["screened"] >= 1, hm2["screened"] >= 0.1 * hm2["m"]
    p3 = all(r["reason"] == "certified" and r["ratio_bound_certified"] >= bm[r["name"]]["ratio_bound_certified"] - 1e-7 for r in h["cases"])
    p4 = hm2["wall_s"] / bm2["wall_s"] <= 1.05
    data["predictions"], data["s1_m2_a_wall_ratio"] = {"P1": p1, "P2": p2, "P3": p3, "P4": p4}, hm2["wall_s"] / bm2["wall_s"]
    rp = OUT_DIR / "results.json"
    rp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    lines = [
        "# Pre-registered Predictions — §332 Leverage Screening on S1 (#2339)", "",
        f"- **P1:** at head, final `screened` ≥ 1 on S1-M2 A (base: 0). → **{'HIT' if p1 else 'MISS'}** (head={hm2['screened']}, base={bm2['screened']})",
        f"- **P2:** at head, final `screened` ≥ 10 % of m on S1-M2 A. → **{'HIT' if p2 else 'MISS'}** ({hm2['screened']}/{hm2['m']} = {100*hm2['screened']/hm2['m']:.2f} %)",
        f"- **P3:** `reason == \"certified\"` on both cases at head, and `ratio_bound_certified` head ≥ base − 1e-7. → **{'HIT' if p3 else 'MISS'}**",
        f"- **P4:** S1-M2 A wall head/base ≤ 1.05. → **{'HIT' if p4 else 'MISS'}** ({hm2['wall_s']:.2f} / {bm2['wall_s']:.2f} = {data['s1_m2_a_wall_ratio']:.3f}×)", "",
        "## Environment", f"- CPU: {h['env']['cpu_model']} | Python {h['env']['python']} | torch {h['env']['torch']} | threads={h['env']['num_threads']}",
        f"- Base SHA: `{b['git_sha']}` | Head SHA: `{h['git_sha']}`", f"- Frozen check: `{h['frozen_check']}` (exit {h['frozen_check_exit']})", "",
        "## Results", "| Case | Mode | wall (s) | CPU (s) | iters | screened | §332 rounds | min stat/√Bl | ratio_bound_certified | worst_eff_lo | reason |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for k in ("S1-M1_I", "S1-M2_A"):
        for mode, r in (("base", bm[k]), ("head", hm[k])):
            mr = f"{r['final_min_stat_over_sqrt_Bl']:.4f}" if r["final_min_stat_over_sqrt_Bl"] is not None else "—"
            lines.append(f"| {k} | {mode} | {r['wall_s']:.3f} | {r['cpu_s']:.3f} | {r['iterations']} | {r['screened']} | {r['screened_332_per_round']} | {mr} | {r['ratio_bound_certified']:.12f} | {r['worst_efficiency_lower']:.12f} | {r['reason']} |")
    lines += ["", "## Next change to try",
              "- Certify inactive scenarios to restrict the max over k in §332 (b) and tighten the gap term √(G · max_k ℓ_{k,i}) ([Math] #2342).", "",
              "## Report file LF SHA-256",
              f"- `run.py`: `{_sha256_lf(OUT_DIR / 'run.py')}`",
              f"- `results.json`: `{_sha256_lf(rp)}`", ""]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    torch.set_num_threads(1)
    rp = OUT_DIR / "results.json"
    data = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    if MODE == "summary":
        _write_summary(data); print("Wrote summary.md; PREDS:", data["predictions"]); return
    maximin_design(load_case("S1-M1"), "A", method="interior", screen=True)
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks/s1/cases.py"), "--check"], cwd=REPO_ROOT, text=True, capture_output=True)
    sha_dir = SRC_OVERRIDE.parent if SRC_OVERRIDE != REPO_ROOT / "src" else REPO_ROOT
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=sha_dir, text=True).strip()
    cases = [_run_case("S1-M1_I", "S1-M1", "I", MODE), _run_case("S1-M2_A", "S1-M2", "A", MODE)]
    data[MODE] = {
        "git_sha": git_sha, "cmd": " ".join(sys.argv),
        "env": {"cpu_model": _s327._cpu_model(), "python": platform.python_version(), "torch": torch.__version__, "num_threads": torch.get_num_threads()},
        "frozen_check_exit": proc.returncode, "frozen_check": (proc.stdout + proc.stderr).strip(), "cases": cases,
    }
    rp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in cases:
        print(MODE, r["name"], f"wall={r['wall_s']:.2f}s cpu={r['cpu_s']:.2f}s screened={r['screened']} r332={r['screened_332_per_round']} min_r={r['final_min_stat_over_sqrt_Bl']}", flush=True)


if __name__ == "__main__":
    main()
