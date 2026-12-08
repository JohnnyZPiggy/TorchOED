"""Michaelis-Menten local D-optimal design example (P9 gate §175)."""
import math
import torch
from torchoed import approximate_design, jacobian_features


class MichaelisMenten(torch.nn.Module):
    def __init__(self, a: float, b: float):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(float(a), dtype=torch.float64))
        self.b = torch.nn.Parameter(torch.tensor(float(b), dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.a * x.squeeze(-1) / (self.b + x.squeeze(-1))


def main() -> list[dict]:
    X = torch.arange(3001, dtype=torch.float64)[:, None] / 3000.0
    rows = []
    for a, b in ((1.0, 1.0), (2.0, 0.5), (1.0, 0.1)):
        res = approximate_design(jacobian_features(MichaelisMenten(a, b).eval(), X), "D", tol=1e-10)
        w = res["weights"]; m = w > 1e-3
        row = dict(a=a, b=b, value=float(res["value"]), closed_form=math.log(a**2 / (64 * b**2 * (b + 1) ** 6)),
                   support=X[m, 0].tolist(), weights=w[m].tolist())
        print(f"a={a} b={b} support={row['support']} weights={row['weights']} value={row['value']:.10f} cf={row['closed_form']:.10f}")
        rows.append(row)
    return rows


if __name__ == "__main__":
    main()
