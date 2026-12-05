"""Ax stores trials; a fixed BoTorch GP and TorchOED choose information batches."""
import torch
from ax import Client, RangeParameterConfig
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel

from torchoed import information_batch


def main():
    client = Client()
    client.configure_experiment(parameters=[RangeParameterConfig(name="x", bounds=(0., 1.), parameter_type="float")])
    client.configure_optimization(objective="y")
    Xc = torch.linspace(0, 1, 12, dtype=torch.float64)[:, None]

    def complete(points):
        for x in points:
            trial = client.attach_trial(parameters={"x": float(x)})
            client.complete_trial(trial_index=trial, raw_data={"y": float(torch.sin(6 * x))})

    complete(torch.linspace(0, 1, 6, dtype=torch.float64))
    rounds = []
    for r in (1, 2):
        data = client.summarize(trial_statuses=["completed"]).sort_values("trial_index")
        X = torch.tensor(data["x"].tolist(), dtype=torch.float64)[:, None]
        Y = torch.tensor(data["y"].tolist(), dtype=torch.float64)[:, None]
        model = SingleTaskGP(X, Y, covar_module=RBFKernel(), outcome_transform=None)
        model.covar_module.lengthscale = X.new_tensor(0.2)
        model.likelihood.noise = X.new_tensor(0.01)
        model.eval()
        K = model.posterior(Xc).mvn.covariance_matrix.detach()
        out = information_batch(K, 0.01, 3, generator=torch.Generator().manual_seed(r))
        selected = Xc[out["ids"], 0]
        print(f"round {r}: x = {selected.tolist()}, gain = {out['gain']:.12f}")
        rounds.append(dict(X_train=X, K=K, out=out))
        complete(selected)
    return dict(client=client, rounds=rounds, Xc=Xc)


if __name__ == "__main__":
    main()
