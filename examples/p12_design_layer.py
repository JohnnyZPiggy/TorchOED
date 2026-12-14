"""Learn a scalar feature parameter through the certified D-optimal design layer."""

import platform
import time

import torch

from torchoed import approximate_design, d_optimal_layer

GRID = torch.linspace(-1., 1., 41, dtype=torch.float64)
TARGET = GRID.new_tensor(.7)
LEARNING_RATE = .25
BASELINE_MAIN = "fb82fe1d7b6b1734b64094ebdcba114e6973b5"


def features(x, theta):
    return torch.stack((torch.ones_like(x), x, theta * x.square()), dim=-1)


def loss(theta, information):
    target = features(TARGET, theta)
    return (target @ torch.linalg.solve(information, target)) / (1 + theta.square())


def direct_loss(theta):
    F = features(GRID, theta)
    weights = approximate_design(F, "D", tol=1e-13)["weights"]
    return loss(theta, F.mT @ (weights[:, None] * F))


def main():
    torch.set_num_threads(1)
    started = time.perf_counter()
    print(f"CPU: {platform.processor()}; OS: {platform.platform()}; Python {platform.python_version()}; "
          f"torch {torch.__version__}; main {BASELINE_MAIN}; one CPU thread.")
    print()
    print("## Gradient checks")
    print()
    print("| theta | Certified | Autograd | Central difference | Relative error |")
    print("|---:|---|---:|---:|---:|")
    for start in (.5, 2.):
        theta = GRID.new_tensor(start).requires_grad_()
        result = d_optimal_layer(features(GRID, theta))
        if not result["certified"]:
            print(f"| {start} | False | NOT_RUN | NOT_RUN | — |")
            continue
        derivative, = torch.autograd.grad(loss(theta, result["information"]), theta)
        h = 1e-6
        with torch.no_grad():
            fd = (direct_loss(theta + h) - direct_loss(theta - h)) / (2 * h)
        error = float(((derivative - fd) / fd).abs())
        print(f"| {start} | True | {float(derivative):.12g} | {float(fd):.12g} | {error:.6g} |")

    theta = GRID.new_tensor(2.).requires_grad_()
    initial = d_optimal_layer(features(GRID, theta))
    if initial["certified"]:
        weight_derivative = torch.autograd.functional.jacobian(
            lambda parameter: d_optimal_layer(features(GRID, parameter))["weights"], theta)
        print(f"\nInitial weight derivative norm: {float(weight_derivative.norm()):.6g}.")
    else:
        print("\nInitial weight derivative norm: NOT_RUN (uncertified).")

    print("\n## Gradient descent\n")
    print(f"Learning rate: {LEARNING_RATE:g}.\n")
    print("| Step | theta | Loss | Certified | Support size |")
    print("|---:|---:|---:|---|---:|")
    for step in range(41):
        result = d_optimal_layer(features(GRID, theta))
        objective = loss(theta, result["information"])
        if step % 5 == 0 or not result["certified"]:
            print(f"| {step} | {float(theta.detach()):.12g} | {float(objective.detach()):.12g} | "
                  f"{result['certified']} | {int(result['support'].sum())} |")
        if not result["certified"]:
            print(f"\nStopped at theta {float(theta.detach()):.12g}: support certificate did not pass.")
            break
        if step < 40:
            derivative, = torch.autograd.grad(objective, theta)
            theta = (theta - LEARNING_RATE * derivative).detach().requires_grad_()

    with torch.no_grad():
        scan = torch.linspace(.1, 4., 401, dtype=GRID.dtype)
        scores = torch.stack([direct_loss(point) for point in scan])
        best = scores.argmin()
    print("\n## Dense scan\n")
    print("| Result | theta | Loss |")
    print("|---|---:|---:|")
    print(f"| Best of 401 scan points | {float(scan[best]):.12g} | {float(scores[best]):.12g} |")
    print(f"| Descent step {step} | {float(theta.detach()):.12g} | {float(objective.detach()):.12g} |")
    print(f"\nWall time: {time.perf_counter() - started:.3f} s.")


if __name__ == "__main__":
    main()
