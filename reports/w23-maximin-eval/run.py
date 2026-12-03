import json, platform, time
from pathlib import Path
import torch
from torchoed import maximin_certificate, weighted_information
p=Path(__file__).resolve().parent;root=p.parents[1];torch.set_num_threads(1);start=time.perf_counter()
inp=json.loads((root/'reports/w22-prior-logistic/inputs.json').read_text());record=json.loads((root/'reports/w22-prior-logistic/solver_weights.json').read_text())
x=torch.tensor(inp['x'],dtype=torch.float64);features=[]
for a,b in inp['parset']:
    prob=torch.sigmoid(b*(x-a));s=(prob*(1-prob)).sqrt();features.append(torch.stack((-b*s,(x-a)*s),1))
F=torch.stack(features);uniform=F.new_full((len(x),),1/len(x));B=torch.stack([weighted_information(X,uniform) for X in F]);rows=[]
for c in ['D','A','I']:
    for name,w in [('production',F.new_tensor(record['criteria'][c]['weights'])),('uniform',uniform)]:
        result=maximin_certificate(F,w,c,**({'B':B} if c=='I' else {}));row=dict(criterion=c,design=name,**{k:v.tolist() if isinstance(v,torch.Tensor) else v for k,v in result.items()})
        if c=='D':
            values=torch.stack([torch.linalg.slogdet(weighted_information(X,w)).logabsdet for X in F]);a=result['local_values']
            dense=float(torch.exp(((values-a)/2).min()));formula=float(torch.exp(torch.min((result['scenario_values']-a)/F.shape[-1])))
            enclosed=float(torch.exp(((values-a)/F.shape[-1]+result['local_bounds'].log()).min()))
            row.update(independent_enclosed_lower=enclosed,enclosure_check='PASS' if abs(enclosed-result['worst_efficiency_lower'])<=1e-12*abs(enclosed) else 'FAIL',independent_worst_standardized=dense,independent_D_check='PASS' if abs(dense-formula)<=1e-12*abs(formula) else 'FAIL',dense_value_max_error=float((values-result['scenario_values']).abs().max()))
        rows.append(row)
out=dict(source_sha='2aa2a3086c3334bfea3e3a9df1ab7966c2d63539',production_source_sha=record['source_sha'],python=platform.python_version(),torch=torch.__version__,cpu=platform.processor(),threads=torch.get_num_threads(),rows=rows)
(p/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
lines=['# W23 common-design maximin certificate evaluation','',f"Source {out['source_sha']}; Python {out['python']}, torch {out['torch']}, CPU {out['cpu']}, one thread.",'W22 frozen four scenarios/production weights reused; I moments fixed at uniform design. Local normalizer solves only, no common-design optimization/R/GPU.','']+[f"{r['criterion']} {r['design']}: worst_efficiency_lower={r['worst_efficiency_lower']:.17g}, ratio_bound={r['ratio_bound']:.17g}; D check={r.get('independent_D_check','not applicable')}." for r in rows]+['Finite-scenario bounds only; no true-prior guarantee or interpretation beyond these values.']
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n');print(f'calculation wall {time.perf_counter()-start:.6f}s')
