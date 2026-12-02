import csv, itertools, json, platform, sys, time
from pathlib import Path
import torch
from torchoed import approximate_design
p=Path(__file__).resolve().parent; torch.set_num_threads(1); started=time.perf_counter()
if '--freeze' in sys.argv:
    with (p/'Fx.csv').open('x',newline='',encoding='utf-8') as out:
        writer=csv.writer(out); writer.writerow(['problem','features'])
        for name,k,levels in [('H57',2,[-1.,-.5,0.,.5,1.]),('H58',1,[-1.+i/10 for i in range(21)]),('H59',3,[-1.,0.,1.])]:
            for x in itertools.product(levels,repeat=k):
                f=[1.,*x,*(x[i]*x[j] for i in range(k) for j in range(i+1,k)),*(v*v for v in x)]
                if name=='H58': f.append(x[0]**3)
                writer.writerow([name,json.dumps(f)])
    sys.exit()
ref=json.loads((p/'r.json').read_text());rt=json.loads((p/'runtime.json').read_text());rows={};results={}
with (p/'Fx.csv').open(newline='',encoding='utf-8') as inp:
    for row in csv.DictReader(inp): rows.setdefault(row['problem'],[]).append(json.loads(row['features']))
for name,r in ref.items():
    if r['status']!='PASS': results[name]=r; continue
    F=torch.tensor(rows[name],dtype=torch.float64); B=F.T@F/len(F);crit=r['criterion']
    design=approximate_design(F,crit,**({'B':B} if crit=='I' else {}));wt=design['weights'];wr=torch.tensor(r['weights'],dtype=torch.float64)
    Mt=F.T@(wt[:,None]*F);Mr=F.T@(wr[:,None]*F)
    metric=float(torch.exp((torch.linalg.slogdet(Mt).logabsdet-torch.linalg.slogdet(Mr).logabsdet)/F.shape[1])) if crit=='D' else float(torch.trace((B if crit=='I' else torch.eye(F.shape[1],dtype=F.dtype))@torch.linalg.inv(Mr))/torch.trace((B if crit=='I' else torch.eye(F.shape[1],dtype=F.dtype))@torch.linalg.inv(Mt)))
    weights={side:dict(sum=float(w.sum()),minimum=float(w.min()),check=bool(abs(w.sum()-1)<=1e-9 and (w>=0).all())) for side,w in [('torch',wt),('R',wr)]}
    results[name]=dict(criterion=crit,R_call=r['call'],metric=metric,verdict='MATCH' if metric>=1-1e-6 else 'NO MATCH',efficiency_bound=design['efficiency_bound'],iterations=design['iterations'],weights=weights)
report=dict(run_id=rt['run_id'],R_source_sha=rt['source_sha'],R=rt['R_version'],OptimalDesign=rt['packages'].get('OptimalDesign'),Python=platform.python_version(),torch=torch.__version__,problems=results)
(p/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
summary=['# W21 frozen H57–H59','',f"R run {rt['run_id']}; {rt['R_version']}; OptimalDesign {rt['packages'].get('OptimalDesign')}; Python {platform.python_version()}; torch {torch.__version__}.",'Default R od_REX and TorchOED approximate_design settings; H59 B=F.T@F/27; shared torch float64 information-matrix metrics; MATCH iff metric >= 1-1e-6.','One frozen input export and one R dispatch; no tuning, substitute calls or scientific reruns.','']+[f"{name}: {json.dumps(r)}" for name,r in results.items()]
(p/'summary.md').write_text('\n'.join(summary)+'\n',encoding='utf-8',newline='\n')
print(f'Reproduced results.json; wall {time.perf_counter()-started:.6f}s')
