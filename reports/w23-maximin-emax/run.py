import json, platform
from pathlib import Path
import torch
from torchoed import approximate_design, maximin_certificate
torch.set_num_threads(1);p=Path(__file__).resolve().parent
parameters=[.5,1.,2.,4.,8.];x=torch.arange(101,dtype=torch.float64)/10
features=lambda x,k:torch.stack((torch.ones_like(x),x/(k+x),-x/(k+x).square()),-1)
F=torch.stack([features(x,k) for k in parameters])
designs={'uniform':F.new_full((101,),1/101)}
designs.update({f'local_D_ED50{k}':approximate_design(F[j],'D')['weights'] for j,k in enumerate(parameters)})
upper=[]
for k in parameters:
    X=features(F.new_tensor([0,10*k/(2*k+10),10]),k);M=X.T@X/3
    upper.append(float(torch.linalg.slogdet(M).logabsdet))
rows=[]
for name,w in designs.items():
    for c in ['D','A']:
        r=maximin_certificate(F,w,c);row=dict(design=name,criterion=c,weights=w.tolist(),**{k:v.tolist() if isinstance(v,torch.Tensor) else v for k,v in r.items()})
        if c=='D':row['continuous_D_upper_checks']=[dict(parameter=k,local_value=float(a),upper=b,status='PASS' if a<=b+1e-10 else 'FAIL') for k,a,b in zip(parameters,r['local_values'],upper)]
        rows.append(row)
out=dict(source_sha='a10b24f067c7137cb3d0da6b93689e79e48272a2',python=platform.python_version(),torch=torch.__version__,cpu=platform.processor(),threads=1,parameters=parameters,continuous_D_upper=upper,rows=rows)
(p/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
lines=['# Emax finite-scenario certificates (#909)',f"Source{out['source_sha']};Python{out['python']},torch{out['torch']},CPU{out['cpu']},one thread.",'Frozen x=k/10,k0–100,E0=0,Emax1,ED50.5/1/2/4/8;uniform and five default localD designs;default D/A certificates.','Continuous D upper bound: equal weights at0,10*ED50/(2*ED50+10),10;all30 per-scenario local-value checks '+('PASS' if all(q['status']=='PASS' for r in rows for q in r.get('continuous_D_upper_checks',[])) else 'FAIL')+'.']
lines += [f"{r['design']},{r['criterion']}: worst={r['worst_efficiency_lower']:.15g},ratio={r['ratio_bound']:.15g}" for r in rows]
lines+=['Finite supplied scenarios only;no common optimizer,R,GPU or tuning.']
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
