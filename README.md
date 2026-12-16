# Feature scaling vs. distribution transforms

Compare min-max scaling and standardization with three nonlinear
transformations on the same skewed data. Positive affine rescaling
preserves skewness, even when the mean, variance and units change.
Log, square-root and Box-Cox transforms can change the shape.

The script generates a right-skewed synthetic "income" feature (lognormal,
20k samples) and produces a 2×3 histogram grid:

- **Top row** — original, min-max scaled, standardized: three identical
  shapes with different x-axes, and identical skewness statistics.
- **Bottom row** — log, square root and Box-Cox. Compare how much each
  reduces the skew of this particular sample.

Read the printed skewness and range tables together. Two features can
have different ranges and the same skewness.

The two scaling functions are written inline for transparency; they are
numerically equivalent to scikit-learn's
[`MinMaxScaler` and `StandardScaler`](https://github.com/scikit-learn/scikit-learn),
and Box-Cox comes from [SciPy](https://github.com/scipy/scipy).

![Feature scaling vs. distribution transforms workflow from Lognormal income samples to Compare histograms, ranges and skewness](docs/architecture.svg)

## Code map

| File | Responsibility |
| --- | --- |
| `demo.py` | Everything: data generation, the two scalers, the three transforms, the histogram grid, and the skewness/range tables. |
| `requirements.txt` | numpy, scipy, matplotlib. |

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Output: `scaling_vs_transforms.png` (gitignored) plus the console tables.
Takeaway to keep: *scaling answers "what units?", transformation answers
"what shape?"* — they solve different problems and are not interchangeable.
