import json, math, platform, time, sys, subprocess, os
from pathlib import Path
import torch
from torchoed import approximate_design, a_optimality, d_optimality, i_optimality, weighted_information

DIR = Path(__file__).resolve().parent


def score_weights(criterion: str, feats: list[torch.Tensor], prob: list[float], w: torch.Tensor, w_unif: torch.Tensor) -> dict:
    scores, sensitivities = [], []
    for F in feats:
        M = weighted_information(F, w)
        H = torch.linalg.inv(M)
        R = F @ H
        C = weighted_information(F, w_unif) if criterion == "I" else torch.eye(F.shape[1], dtype=F.dtype)
        sensitivities.append((F*R).sum(1) if criterion == "D" else (R*(R@C)).sum(1))
        if criterion == "D":
            scores.append(float(d_optimality(M)))
        elif criterion == "A":
            scores.append(float(-a_optimality(M)))
        else:
            scores.append(float(-i_optimality(M, weighted_information(F, w_unif))))
    mean_val = sum(p * v for p, v in zip(prob, scores))
    sensitivity = sum(p*v for p,v in zip(prob,sensitivities))
    bound = (feats[0].shape[1] if criterion == "D" else mean_val)/float(sensitivity.max())
    return {"scenario_scores": scores, "mean_objective": mean_val, "equivalent_r_cost": -mean_val if criterion == "D" else mean_val, "fresh_bound": bound}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    inp = json.loads((DIR / "inputs.json").read_text(encoding="utf-8"))
    ref = json.loads((DIR / "r.json").read_text(encoding="utf-8"))
    rt = json.loads((DIR / "runtime.json").read_text(encoding="utf-8"))
    x = torch.tensor(inp["x"], dtype=torch.float64)
    w_unif = torch.full((len(inp["x"]),), 1.0 / len(inp["x"]), dtype=torch.float64)
    feats = []
    for a, b in inp["parset"]:
        p = torch.sigmoid(b * (x - a))
        s = torch.sqrt(p * (1.0 - p))
        feats.append(torch.stack((-b * s, (x - a) * s), dim=-1))
    weights_path = DIR / "solver_weights.json"
    if '--solve' in sys.argv:
        trail = dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            accepted_source_sha='f5028eba76af68a8fffe9bb25462b8cc7678174b',python=platform.python_version(),torch=torch.__version__,
            cpu=platform.processor(),threads=torch.get_num_threads(),seeds='none; frozen four scenarios',
            arguments=dict(tol=1e-9,max_iter=100000,prior_batch_size=32,initial_weights='default uniform'),
            criteria={c:dict(status='NOT_RUN') for c in inp['criteria']})
        save = lambda: weights_path.write_text(json.dumps(trail,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        with weights_path.open('x',encoding='utf-8') as f: f.write(json.dumps(trail))
        X = torch.stack(feats); B = torch.stack([weighted_information(F,w_unif) for F in feats])
        for crit in inp['criteria']:
            row=trail['criteria'][crit];row['status']='RUNNING';save();tick=time.perf_counter()
            try:
                result=approximate_design(X,crit,prior_batch_size=32,**({'B':B} if crit=='I' else {}))
                row.update(status='PASS',weights=result['weights'].tolist(),value=float(result['value']),
                    bound=result['efficiency_bound'],iterations=result['iterations'],wall_seconds=time.perf_counter()-tick)
            except Exception as exc:
                row.update(status='BLOCKED',error=repr(exc),wall_seconds=time.perf_counter()-tick);save();break
            save()
        print('Once-only solves recorded');return
    trail=json.loads(weights_path.read_text(encoding='utf-8'))
    criteria_out = {}
    for crit in inp["criteria"]:
        raw = ref[crit]
        if raw.get("status") != "PASS":
            criteria_out[crit] = {"status": raw.get("status", "NOT_RUN"), "raw": raw, "verdict": "NOT_RUN"}
            continue
        wr = torch.tensor(raw["weights"], dtype=torch.float64)
        r_eval = score_weights(crit, feats, inp["prob"], wr, w_unif)
        u_eval = score_weights(crit, feats, inp["prob"], w_unif, w_unif)
        w_sum, w_min = float(wr.sum()), float(wr.min())
        w_ok = bool(abs(w_sum - 1.0) <= 1e-9 and w_min >= 0.0)
        abs_diff = abs(r_eval["equivalent_r_cost"] - raw["cost"])
        rel_diff = abs_diff / max(abs(raw["cost"]), 1e-30)
        cost_ok = bool(math.isclose(r_eval["equivalent_r_cost"], raw["cost"], rel_tol=1e-10, abs_tol=1e-10))
        criteria_out[crit] = {
            "status": "PASS", "verdict": "PASS" if (w_ok and cost_ok) else "FAIL",
            "r_weights_check": {"sum": w_sum, "min": w_min, "nonnegative": bool(w_min >= 0.0), "ok": w_ok},
            "r_scored": r_eval, "uniform_scored": u_eval,
            "r_reported_cost": raw["cost"], "abs_diff": abs_diff, "rel_diff": rel_diff, "cost_match_1e_10": cost_ok, "raw": raw,
        }
        solver=trail['criteria'][crit]
        if solver['status']!='PASS':
            criteria_out[crit]['solver']=solver;criteria_out[crit]['solver_verdict']='NOT_RUN';continue
        wt=torch.tensor(solver['weights'],dtype=torch.float64)
        fresh=score_weights(crit,feats,inp['prob'],wt,w_unif)
        value=fresh['mean_objective'] if crit=='D' else -fresh['mean_objective']
        metric=math.exp((fresh['mean_objective']-r_eval['mean_objective'])/2) if crit=='D' else r_eval['mean_objective']/fresh['mean_objective']
        checks=dict(value=math.isclose(value,solver['value'],rel_tol=1e-10,abs_tol=1e-10),
            bound=math.isclose(fresh['fresh_bound'],solver['bound'],rel_tol=1e-10,abs_tol=1e-10),
            weights=bool(abs(wt.sum()-1)<=1e-9 and (wt>=0).all()))
        criteria_out[crit].update(solver=solver,solver_scored=fresh,relative_efficiency=metric,
            solver_verdict='MATCH' if metric>=1-1e-6 else 'NO MATCH',checks=checks,
            solver_weight_sum=float(wt.sum()),solver_weight_min=float(wt.min()),
            value_abs_error=abs(value-solver['value']),bound_abs_error=abs(fresh['fresh_bound']-solver['bound']),
            certificate_target_met=solver['bound']>=1-1e-9)
    out = {
        "run_id": rt["run_id"], "r_source_sha": rt["source_sha"], "r_wall_seconds": rt["wall_seconds"],
        "R_version": rt["R_version"], "ICAOD_version": rt["packages"].get("ICAOD"),
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "cpu_model": "AMD Ryzen 7 4800H", "cpu_threads": torch.get_num_threads(),
        "solver_source_sha":trail["source_sha"], "solver_accepted_source_sha":trail["accepted_source_sha"],
        "rseed": inp["rseed"], "iter": inp["iter"], "criteria": criteria_out,
    }
    (DIR / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    lines=['# W22 production common-prior comparison','',f"Source {trail['source_sha']}; accepted production {trail['accepted_source_sha']}; R run {rt['run_id']}, R source {rt['source_sha']}.",
        f"Python {platform.python_version()}, torch {torch.__version__}, CPU AMD Ryzen7 4800H, one thread; R {rt['R_version']}, ICAOD {rt['packages'].get('ICAOD')}.",
        'Frozen four equally weighted scenarios and three candidate IDs; default tol1e-9/max_iter100000/uniform initialization, prior_batch_size32. Exactly one --solve stage, no retuning/R rerun.',
        'Shared CPU float64 objective and independent dense inverse sensitivities; equality rtol=atol1e-10. MATCH iff finite-prior relative efficiency >=1-1e-6; certificate target recorded separately.']
    lines += [f"{c}: {json.dumps({k:v for k,v in row.items() if k in ('solver_verdict','relative_efficiency','checks','certificate_target_met','value_abs_error','bound_abs_error','solver_scored','solver')})}" for c,row in criteria_out.items()]
    lines += ['R I moments are fixed uniform candidate moments, independent of design weights. R Maximum_Iteration outcomes retained; no continuous-domain/true-prior certificate.',
        'Default compare.py rescored recorded weights only; no optimization call. Solve wall times are provenance, not cross-host speed claims.']
    (DIR/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print(f"Wrote results.json in {time.perf_counter() - t0:.6f}s")


if __name__ == "__main__":
    main()
