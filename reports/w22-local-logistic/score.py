"""Published ICAOD log3: finite-candidate Bernoulli local design."""
import json, math, platform, subprocess
from pathlib import Path
import torch
from torchoed import jacobian_features, approximate_design, weighted_information, d_optimality
torch.set_num_threads(1)
p=Path(__file__).resolve().parent
x=torch.tensor([1.,2.,3.],dtype=torch.float64)
class Logit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.b0=torch.nn.Parameter(torch.tensor(-4.,dtype=torch.float64))
        self.b1=torch.nn.Parameter(torch.tensor(1.3333,dtype=torch.float64))
    def forward(self,x):
        return self.b0+self.b1*x
model=Logit()
prob=model(x).detach().sigmoid()
F=jacobian_features(model,x,params=["b0","b1"])*(prob*(1-prob)).sqrt()[:,None]
ref=json.loads((p/"r.json").read_text())
rt=json.loads((p/"runtime.json").read_text())
answer=approximate_design(F,"D")
score=lambda w: float(d_optimality(weighted_information(F,torch.tensor(w,dtype=torch.float64))))
value=float(d_optimality(weighted_information(F,answer["weights"])))
reference=score(ref["weights"])
eff=math.exp((value-reference)/2)
closed=score([.5,0,.5])
error=abs(reference+ref["negative_logdet"])
ok=eff>=1-1e-8 and answer["efficiency_bound"]>=1-1e-9 and abs(value-closed)<=1e-10 and error<=1e-10
result=dict(status="PASS" if ok else "FAIL",run_id=rt["run_id"],R=rt["R_version"],ICAOD=rt["packages"]["ICAOD"],R_source_sha=rt["source_sha"],torch_source_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),python=platform.python_version(),torch=torch.__version__,cpu=platform.processor(),threads=1,seed=1,x=x.tolist(),parameters=[-4,1.3333],R_weights=ref["weights"],weights=answer["weights"].tolist(),logdet=value,R_logdet=reference,closed_logdet=closed,efficiency_vs_R=eff,finite_candidate_bound=answer["efficiency_bound"],R_sign_error=error)
(p/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2))
