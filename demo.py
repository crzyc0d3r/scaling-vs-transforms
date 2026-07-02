"""Scaling changes a feature's range; it never changes its distribution.

Generates a right-skewed synthetic 'income' feature, then shows side by side
that min-max scaling and standardization leave the shape (and the skewness
statistic) untouched, while log / sqrt / Box-Cox transforms actually reshape
the distribution. If your goal is to remove skew, scaling will never do it —
reach for a transformation instead.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def min_max(x):
    """Rescale to [0, 1] — equivalent to sklearn's MinMaxScaler."""
    return (x - x.min()) / (x.max() - x.min())


def standardize(x):
    """Zero mean, unit variance — equivalent to sklearn's StandardScaler."""
    return (x - x.mean()) / x.std()


def main():
    rng = np.random.default_rng(42)
    income = rng.lognormal(mean=10.5, sigma=0.6, size=20_000)

    panels = [
        # Top row: range changes, shape is untouched.
        ("original", income),
        ("min-max scaled", min_max(income)),
        ("standardized", standardize(income)),
        # Bottom row: the distribution itself is reshaped.
        ("log transform", np.log(income)),
        ("sqrt transform", np.sqrt(income)),
        ("Box-Cox transform", stats.boxcox(income)[0]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (label, values) in zip(axes.ravel(), panels):
        ax.hist(values, bins=80, color="#4477aa")
        ax.set_title(f"{label}\nskewness = {stats.skew(values):.3f}")
        ax.set_yticks([])
    fig.suptitle("Top row: range changes, shape identical. "
                 "Bottom row: shape actually changes.")
    fig.tight_layout()
    fig.savefig("scaling_vs_transforms.png", dpi=150)
    print("Wrote scaling_vs_transforms.png")

    print("\nSkewness summary (scaling rows should match the original):")
    for label, values in panels:
        print(f"  {label:20s} {stats.skew(values):8.3f}")

    print("\nRange summary (this is all scaling ever changes):")
    for label, values in panels:
        print(f"  {label:20s} min = {values.min():12.3f}   "
              f"max = {values.max():12.3f}")


if __name__ == "__main__":
    main()
