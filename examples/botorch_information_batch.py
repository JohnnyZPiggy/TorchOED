"""BoTorch latent posterior covariance into a TorchOED information-gain batch."""
import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel

from torchoed import information_batch


def main():
    torch.manual_seed(0)
    X = torch.linspace(0, 1, 6, dtype=torch.float64)[:, None]
    Y = torch.sin(6 * X)
    model = SingleTaskGP(X, Y, covar_module=RBFKernel(), outcome_transform=None)
    # Python scalar setters otherwise round through the default float32 dtype.
    model.covar_module.lengthscale = X.new_tensor(0.2)
    model.likelihood.noise = X.new_tensor(0.01)
    model.eval()
    Xc = torch.linspace(0, 1, 12, dtype=torch.float64)[:, None]
    K = model.posterior(Xc).mvn.covariance_matrix.detach()
    out = information_batch(K, 0.01, 3, generator=torch.Generator().manual_seed(0))
    print(f"selected x = {Xc[out['ids'], 0].tolist()}")
    print(f"information gain = {out['gain']:.12f}")
    return dict(K=K, noise=0.01, X=X, Xc=Xc, out=out)


if __name__ == "__main__":
    main()
