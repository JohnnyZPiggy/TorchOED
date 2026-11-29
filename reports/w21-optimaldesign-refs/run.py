import csv, itertools, json, platform, sys, time
from pathlib import Path
import torch
p = Path(__file__).resolve().parent; torch.set_num_threads(1); start = time.perf_counter()
def save(name, value): (p/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
if '--freeze' in sys.argv:
    with (p/'Fx.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out); writer.writerow(['problem', 'features'])
        for name, k, levels, degree in [('P1',1,[-1+i/50 for i in range(101)],2), ('P2',3,[-1,-.5,0,.5,1],2), ('P3',2,[-1+i/5 for i in range(11)],2), ('P4',1,[-1+i/20 for i in range(41)],3)]:
            for x in itertools.product(levels, repeat=k):
                f = [1.0, *x, *(x[i]*x[j] for i in range(k) for j in range(i+1,k)), *(v*v for v in x)]
                if degree == 3: f.append(x[0]**3)
                writer.writerow([name, json.dumps(f)])
    sys.exit()
ref = json.loads((p/'r.json').read_text()); rt = json.loads((p/'runtime.json').read_text()); rows = {}
with (p/'Fx.csv').open(newline='', encoding='utf-8') as inp:
    for row in csv.DictReader(inp): rows.setdefault(row['problem'], []).append(json.loads(row['features']))
results = {}; checks = []; summary = ['# Frozen OptimalDesign 1.0.1 references', '', 'Column order: intercept, linear terms, lexicographic two-factor interactions, squares; P4 appends cubic.', 'P4 uses crit="I": the package integrates uniformly over Fx itself (Fx_ItoA), with no separate region argument.', 'R scales: D = exp(logdet/p); A = p/trace(inv M); I = trace(B)/trace(B inv M).', '', f'R run {rt["run_id"]}; {rt["R_version"]}; OptimalDesign {rt["packages"]["OptimalDesign"]}; Python {platform.python_version()}; torch {torch.__version__}.', '']
for name, data in ref.items():
    F = torch.tensor(rows[name], dtype=torch.float64); w = torch.tensor(data['weights'], dtype=torch.float64); m, d = F.shape
    M = F.T @ (w[:,None]*F); inv = torch.linalg.inv(M); crit = data['criterion']
    B = F.T@F/m if crit == 'I' else torch.eye(d, dtype=torch.float64)
    phi = torch.linalg.slogdet(M).logabsdet if crit == 'D' else torch.trace(B@inv)
    g = (F@inv*F).sum(1) if crit == 'D' else (F@(inv@B@inv)*F).sum(1)
    bound = float((d if crit == 'D' else phi)/g.max())
    scaled = float(torch.exp(phi/d) if crit == 'D' else (torch.trace(B) if crit == 'I' else d)/phi)
    error = abs(scaled-data['scalars']['Phi.best'])/abs(data['scalars']['Phi.best'])
    ok = bound >= 1-1e-9 and error <= 1e-10; checks.append(ok)
    support = [{'index_1based': i+1, 'features': rows[name][i], 'weight': float(v)} for i,v in enumerate(w) if v > 1e-8]
    results[name] = dict(call=data['call'], criterion=crit, torch_value=float(phi), R_value=data['scalars']['Phi.best'], torch_on_R_scale=scaled, relative_error=error, certified_bound=bound, consistency='PASS' if ok else 'FAIL', support=support)
    summary += [f'## {name} ({crit})', f'`{data["call"]}`', f'R value {data["scalars"]["Phi.best"]:.17g}; torch value {float(phi):.17g}; torch on R scale {scaled:.17g}; relative error {error:.6g}; bound {bound:.17g}; {results[name]["consistency"]}.', 'Support (1-based row, features, weight):', *[f'- {s["index_1based"]}: {s["features"]}, {s["weight"]:.17g}' for s in support], '']
w = torch.tensor(ref['P1']['weights'], dtype=torch.float64); expected = torch.zeros(101, dtype=torch.float64); expected[[0,50,100]]=1/3
closed = bool(torch.allclose(w,expected,atol=1e-6,rtol=0)); checks.append(closed)
save('results.json', dict(run_id=rt['run_id'], source_sha=rt['source_sha'], R=rt['R_version'], OptimalDesign=rt['packages']['OptimalDesign'], Python=platform.python_version(), torch=torch.__version__, problems=results, P1_closed_form='PASS' if closed else 'FAIL', passed=sum(checks), failed=len(checks)-sum(checks)))
summary += [f'Checks: {sum(checks)} PASS, {len(checks)-sum(checks)} FAIL; P1 closed-form: {closed}.', 'No calls changed or scientific reruns after observing results.']
(p/'summary.md').write_text('\n'.join(summary)+'\n',encoding='utf-8',newline='\n')
print(f'{sum(checks)} PASS {len(checks)-sum(checks)} FAIL; wall {time.perf_counter()-start:.6f}s')
