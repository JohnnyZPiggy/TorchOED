"""Williams crossover design for four treatments and its first-order carryover counts (Williams 1949)."""
from torchoed.crossover import carryover_counts, williams_design


def main():
    design = williams_design(4)
    counts = carryover_counts(design, 4)
    print("sequences (rows) by periods (columns):")
    for row in design.tolist():
        print(" ", row)
    print("carryover counts [preceding, following]:")
    for row in counts.tolist():
        print(" ", row)
    return design, counts


if __name__ == "__main__":
    main()
