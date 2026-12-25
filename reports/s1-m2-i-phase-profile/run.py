"""CPU phase profile of S1-M2 and S1-M1 maximin I (#2319)."""
from __future__ import annotations

import importlib.util, json, subprocess, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

spec = importlib.util.spec_from_file_location("s1_cuda_a_outer", REPO / "reports/s1-cuda-a-outer-profile/run.py")
outer_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(outer_mod)
load_case, maximin_design = outer_mod.load_case, outer_mod.maximin_design
ip_mod, mm_mod = outer_mod.ip_mod, outer_mod.mm_mod


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True)
    return out.splitlines()[0].strip() if out.strip() else "unknown"


def _make_B(k: int) -> torch.Tensor:
    B = torch.eye(2, dtype=torch.float64).unsqueeze(0).repeat(k, 1, 1)
    B[:, 0, 0] += 0.5
    return B


def _profile_one(name: str, F: torch.Tensor, B: torch.Tensor) -> dict:
    m_full = int(F.shape[1])
    names = ["_maximin_locals", "_maximin_active_set", "solve_sub", "scan_initial_full",
             "scan_lazy_rounds", "scan_eval_sub", "_maximin_screen_i",
             "_maximin_ratio_certified_i", "_maximin_lazy_upper", "_score_envelope"]
    stats = {k: {"calls": 0, "inclusive_s": 0.0} for k in names}
    scan_rounds: list[dict] = []
    in_sub = outer_n = 0

    def rec(k: str, dt: float) -> None:
        stats[k]["calls"] += 1
        stats[k]["inclusive_s"] += dt

    def wrap(k: str, fn):
        def w(*a, **kw):
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                rec(k, time.perf_counter() - t0)
        return w

    def wrap_eval(fn):
        def w(F_in, *a, **kw):
            nonlocal outer_n
            n_eval = int(F_in.shape[1])
            t0 = time.perf_counter()
            try:
                return fn(F_in, *a, **kw)
            finally:
                dt = time.perf_counter() - t0
                if in_sub:
                    rec("scan_eval_sub", dt)
                else:
                    outer_n += 1
                    bucket = "scan_initial_full" if (outer_n == 1 and n_eval == m_full) else "scan_lazy_rounds"
                    rec(bucket, dt)
                    scan_rounds.append({"call": outer_n, "kind": bucket, "n_eval": n_eval, "s": dt})
        return w

    orig_as = mm_mod._maximin_active_set

    def wrap_as(F_in, criterion, B_in, local, bounds, init_support, solve_sub, tol, **kwargs):
        def w_sub(*a, **kw):
            nonlocal in_sub
            t0 = time.perf_counter(); in_sub += 1
            try:
                return solve_sub(*a, **kw)
            finally:
                in_sub -= 1; rec("solve_sub", time.perf_counter() - t0)
        t0 = time.perf_counter()
        try:
            return orig_as(F_in, criterion, B_in, local, bounds, init_support, w_sub, tol, **kwargs)
        finally:
            rec("_maximin_active_set", time.perf_counter() - t0)

    patches = [
        (mm_mod, "_maximin_locals", wrap("_maximin_locals", mm_mod._maximin_locals)),
        (mm_mod, "_maximin_active_set", wrap_as),
        (ip_mod, "_maximin_evaluate", wrap_eval(ip_mod._maximin_evaluate)),
        (ip_mod, "_maximin_screen_i", wrap("_maximin_screen_i", ip_mod._maximin_screen_i)),
        (ip_mod, "_maximin_ratio_certified_i", wrap("_maximin_ratio_certified_i", ip_mod._maximin_ratio_certified_i)),
        (ip_mod, "_maximin_lazy_upper", wrap("_maximin_lazy_upper", ip_mod._maximin_lazy_upper)),
        (ip_mod, "_score_envelope", wrap("_score_envelope", ip_mod._score_envelope)),
    ]
    origs = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in patches]
    for mod, attr, repl in patches:
        setattr(mod, attr, repl)
    try:
        tw0, tc0 = time.perf_counter(), time.process_time()
        res = maximin_design(F, "I", B=B, method="interior", screen=True)
        wall_s, cpu_s = time.perf_counter() - tw0, time.process_time() - tc0
    finally:
        for mod, attr, orig in origs:
            setattr(mod, attr, orig)

    sum_keys = ["_maximin_locals", "solve_sub", "scan_initial_full", "scan_lazy_rounds",
                "_maximin_screen_i", "_maximin_ratio_certified_i", "_maximin_lazy_upper", "_score_envelope"]
    phase_sum = sum(stats[k]["inclusive_s"] for k in sum_keys)
    other_outer_s = wall_s - phase_sum
    for k in stats:
        stats[k]["pct_of_wall"] = 100.0 * stats[k]["inclusive_s"] / wall_s if wall_s > 0 else 0.0
    return {
        "case": name, "m": m_full, "wall_s": wall_s, "cpu_s": cpu_s,
        "iterations": int(res["iterations"]), "reason": str(res["reason"]),
        "ratio_bound_certified": float(res["ratio_bound_certified"]),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "lazy_evals": list(res.get("_lazy_evals", [])), "phases": stats,
        "scan_rounds": scan_rounds, "phase_sum_s": phase_sum,
        "other_outer_s": other_outer_s, "residual_pct": 100.0 * other_outer_s / wall_s if wall_s > 0 else 0.0,
    }


def main() -> None:
    torch.set_num_threads(1)
    t0_w, t0_c = time.perf_counter(), time.process_time()
    chk = subprocess.run([sys.executable, str(REPO / "benchmarks/s1/cases.py"), "--check"], capture_output=True, text=True)
    F1, F2 = load_case("S1-M1"), load_case("S1-M2")
    _ = maximin_design(F1, "I", B=_make_B(F1.shape[0]), method="interior", screen=True)
    r1, r2 = _profile_one("S1-M1", F1, _make_B(F1.shape[0])), _profile_one("S1-M2", F2, _make_B(F2.shape[0]))
    p2 = r2["phases"]
    preds = {
        "P1_locals_ge_40pct": p2["_maximin_locals"]["pct_of_wall"] >= 40.0,
        "P2_cert_i_ge_10pct": p2["_maximin_ratio_certified_i"]["pct_of_wall"] >= 10.0,
        "P3_scans_le_25pct": (p2["scan_initial_full"]["pct_of_wall"] + p2["scan_lazy_rounds"]["pct_of_wall"]) <= 25.0,
    }
    out = {
        "issue": 2319, "cpu_model": _cpu_model(), "python": sys.version.split()[0],
        "torch": torch.__version__, "threads": 1, "cases_check": (chk.stdout + chk.stderr).strip(),
        "total_wall_s": time.perf_counter() - t0_w, "total_cpu_s": time.process_time() - t0_c,
        "predictions": preds, "runs": {"S1-M1": r1, "S1-M2": r2},
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PREDS:", preds, "M1 wall:", round(r1["wall_s"], 2), "M2 wall:", round(r2["wall_s"], 2), "res%:", round(r2["residual_pct"], 2))


if __name__ == "__main__":
    main()
