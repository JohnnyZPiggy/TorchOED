"""Frozen development oracle for the existing local-design pipeline."""
import csv, json, math, platform, subprocess
from pathlib import Path
import torch
from torchoed import approximate_design, d_optimality, jacobian_features, weighted_information

torch.set_num_threads(1)
p = Path(__file__).resolve().parent
rows = list(csv.DictReader((p/"inputs.csv").open()))
x = torch.tensor([float(r["x"]) for r in rows], dtype=torch.float64)
expected = torch.tensor([[float(r["dV"]), float(r["dK"])] for r in rows], dtype=torch.float64)
class MichaelisMenten(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.V = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        self.K = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    def forward(self, x):
        return self.V*x/(self.K+x)
F = jacobian_features(MichaelisMenten().eval(), x, params=["V", "K"])
torch.testing.assert_close(F, expected, rtol=1e-12, atol=1e-12)
ref = json.loads((p/"r.json").read_text())
rt = json.loads((p/"runtime.json").read_text())
answer = approximate_design(F, "D")
score = lambda w: float(d_optimality(weighted_information(F, w)))
reference_logdet = score(torch.tensor(ref["weights"], dtype=torch.float64))
logdet = score(answer["weights"])
efficiency = math.exp((logdet-reference_logdet)/2)
r_error = abs(math.exp(reference_logdet/2)-ref["Phi.best"])/abs(ref["Phi.best"])
closed_error = abs(math.exp(logdet)-1/4096)
ok = efficiency >= 1-1e-8 and answer["efficiency_bound"] >= 1-1e-9 and r_error <= 1e-10 and closed_error <= 1e-12
result = dict(status="PASS" if ok else "FAIL", run_id=rt["run_id"], R=rt["R_version"], OptimalDesign=rt["packages"]["OptimalDesign"], R_source_sha=rt["source_sha"], torch_source_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(), python=platform.python_version(), torch=torch.__version__, cpu=platform.processor(), threads=torch.get_num_threads(), seed=0, parameters=dict(V=1,K=1), weights=answer["weights"].tolist(), R_weights=ref["weights"], logdet=logdet, R_logdet=reference_logdet, efficiency_vs_R=efficiency, efficiency_bound=answer["efficiency_bound"], R_scale_error=r_error, closed_determinant_error=closed_error)
(p/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",encoding="utf-8")
print(json.dumps(result, indent=2))
