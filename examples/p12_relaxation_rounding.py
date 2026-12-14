"""Learn a quadratic scaling with the design layer, then round to exact runs."""

from time import perf_counter

import torch

from torchoed import d_optimal_layer, efficient_rounding, optimal_design

GRID = torch.linspace(-1, 1, 41, dtype=torch.float64)


def features(x, theta):
    return torch.stack((torch.ones_like(x), x, theta * x.square()), dim=-1)


def loss(information, theta):
    target = features(theta.new_tensor(.7), theta)
    return target @ torch.linalg.solve(information, target) / (1 + theta.square())


def information(F, counts, n):
    return F.mT @ (counts[:, None] * F) / n


def rounded_loss(theta, n):
    F = features(GRID, theta)
    layer = d_optimal_layer(F)
    counts = efficient_rounding(layer["weights"], n)["counts"]
    return loss(information(F, counts, n), theta)


def main():
    torch.set_num_threads(1)
    start = perf_counter()
    theta = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=.05)
    for _ in range(40):
        optimizer.zero_grad()
        layer = d_optimal_layer(features(GRID, theta))
        if not layer["certified"]:
            raise RuntimeError("uncertified design support")
        loss(layer["information"], theta).backward()
        optimizer.step()
    F = features(GRID, theta)
    layer = d_optimal_layer(F)
    if not layer["certified"]:
        raise RuntimeError("uncertified final design support")
    derivative = torch.autograd.grad(loss(layer["information"], theta), theta)[0]
    print(f"theta={theta.item():.12g}, layer gradient={derivative.item():.12g}")
    print("| n | Method | D-efficiency | Bound | Loss |")
    print("|---:|---|---:|---:|---:|")
    with torch.no_grad():
        logdet = torch.linalg.slogdet(layer["information"]).logabsdet
        for n in (5, 10, 20, 50):
            rounded = efficient_rounding(layer["weights"], n)
            designs = [("Rounded relaxation, replication allowed (`efficient_rounding`)", rounded["counts"], rounded["epsilon"])]
            exact_unavailable = False
            try:
                exact = optimal_design(F, n, generator=torch.Generator().manual_seed(1737))
            except ValueError as error:
                if str(error) != "n must be an int with m>=n>=p":
                    raise
                exact_unavailable = True
            else:
                designs.append(("Exact, no repeats (`optimal_design`)", torch.bincount(exact["ids"], minlength=len(F)),
                                exact["efficiency_lower_bound"]))
            for label, counts, bound in designs:
                M = information(F, counts, n)
                efficiency = ((torch.linalg.slogdet(M).logabsdet - logdet) / F.shape[1]).exp()
                print(f"| {n} | {label} | {efficiency.item():.12g} | {bound:.12g} | {loss(M, theta).item():.12g} |")
                print(f"counts({n}, {label})={[(i, int(c)) for i, c in enumerate(counts) if c]}")
            if exact_unavailable:
                print(f"| {n} | Exact, no repeats (`optimal_design`) | — | — | N/A — no-repeat exact design needs n ≤ m = 41 |")
            h = 1e-3
            rounded_gradient = (rounded_loss(theta + h, n) - rounded_loss(theta - h, n)) / (2 * h)
            print(f"rounded loss gradient({n})={rounded_gradient.item():.12g}")
    print(f"wall={perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
