"""Grid-free certified D- and A-optimal quadratic designs on the square (P4_GATE §168)."""
from torchoed import continuous_design


def main():
    results = {criterion: continuous_design(2, criterion) for criterion in ("D", "A")}
    for criterion, result in results.items():
        print(f"{criterion}: value {result['value']:.10f}, efficiency >= {result['efficiency_bound']:.8f}, "
              f"{len(result['X'])} support points, {result['iterations']} iterations, stop: {result['reason']}")
        for point, weight in zip(result["X"].tolist(), result["weights"].tolist()):
            print(f"  ({point[0]:+.4f}, {point[1]:+.4f})  weight {weight:.6f}")
    return results


if __name__ == "__main__":
    main()
