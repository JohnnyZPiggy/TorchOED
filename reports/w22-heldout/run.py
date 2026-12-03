import csv, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from torchoed import approximate_design, weighted_information, d_optimality
p=Path(__file__).resolve().parent;torch.set_num_threads(1);started=time.perf_counter()
if '--freeze' in sys.argv:
    for name in ['H60','H61']:
        x=torch.tensor([.1+k/10 for k in range(41)] if name=='H60' else [-2+k/5 for k in range(31)],dtype=torch.float64)
        prob=torch.sigmoid(-.6+.9*x)
        F=torch.stack((x/(.7+x),-1.8*x/(.7+x).square()),1) if name=='H60' else (prob*(1-prob)).sqrt()[:,None]*torch.stack((torch.ones_like(x),x),1)
        with (p/f'Fx_{name}.csv').open('x',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['f0','f1']);writer.writerows(F.tolist())
    sys.exit()
r=json.loads((p/'r.json').read_text(encoding='utf-8'));results={}
for name in ['H60','H61','H62']:
    if name!='H62' and r['cases'][name]['status']!='PASS':results[name]=r['cases'][name];continue
    F=torch.tensor([[[1,0],[0,1]],[[2,0],[0,.5]]],dtype=torch.float64) if name=='H62' else torch.tensor([[float(v) for v in row] for row in list(csv.reader((p/f'Fx_{name}.csv').open()))[1:]],dtype=torch.float64)
    result=approximate_design(F,'A' if name=='H62' else 'D');w=result['weights']
    wr=F.new_tensor([1/3,2/3] if name=='H62' else r['cases'][name]['weights'])
    metric=float((45/8)/((5/8)/w[0]+(5/2)/w[1])) if name=='H62' else float(((d_optimality(weighted_information(F,w))-d_optimality(weighted_information(F,wr)))/2).exp())
    checks={side:dict(sum=float(v.sum()),minimum=float(v.min()),nonnegative=bool((v>=0).all()),check=bool(abs(v.sum()-1)<=1e-9 and (v>=0).all())) for side,v in [('torch',w),('exact' if name=='H62' else 'R',wr)]}
    results[name]=dict(metric=metric,verdict='MATCH' if metric>=1-1e-6 else 'NO MATCH',weights=w.tolist(),value=float(result['value']),efficiency_bound=result['efficiency_bound'],iterations=result['iterations'],weight_checks=checks,reference='exact C*=45/8' if name=='H62' else r['cases'][name]['call'])
report=dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),run_id=r['run_id'],r_source_sha=r['source_sha'],R=r['R'],OptimalDesign=r['OptimalDesign'],Python=platform.python_version(),torch=torch.__version__,cases=results)
(p/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
lines=['# W22 frozen held-out H60–H62','',f"R run {r['run_id']}, source {r['source_sha']}, {r['R']}, OptimalDesign {r['OptimalDesign']}; Python {platform.python_version()}, torch {torch.__version__}.",'Default TorchOED and R settings, one combined R dispatch for H60/H61; H62 exact oracle only. MATCH iff metric>=1-1e-6.','']+[f"{name}: {json.dumps({k:v for k,v in row.items() if k!='weights'})}" for name,row in results.items()]+['No tuning,extra cases or scientific rerun. Required default-script reproduction uses committed inputs and the same defaults; command wall time is printed.']
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
print(f'Wrote results.json; calculation wall {time.perf_counter()-started:.6f}s')
