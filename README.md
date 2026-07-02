# scaling-vs-transforms

A common preprocessing mix-up, settled with one plot: **feature scaling and
standardization change a feature's range — they never change its
distribution.** A skewed feature stays exactly as skewed after MinMax scaling
or standardization; only the axis labels move. If the goal is to eliminate
skew (say, before a model that benefits from roughly Gaussian inputs), you
need a *transformation* — log, square root, or Box-Cox — which genuinely
reshapes the distribution.

The script generates a right-skewed synthetic "income" feature (lognormal,
20k samples) and produces a 2×3 histogram grid:

- **Top row** — original, min-max scaled, standardized: three identical
  shapes with different x-axes, and identical skewness statistics.
- **Bottom row** — log, sqrt, Box-Cox: the shape itself changes, and the
  skewness collapses toward zero.

It also prints a skewness table (scaling rows match the original to the last
decimal — scaling is a linear map, and skewness is invariant under positive
linear maps) and a range table (the only thing scaling does change).

The two scaling functions are written inline for transparency; they are
numerically equivalent to scikit-learn's
[`MinMaxScaler` and `StandardScaler`](https://github.com/scikit-learn/scikit-learn),
and Box-Cox comes from [SciPy](https://github.com/scipy/scipy).

## Code map

| File | Responsibility |
| --- | --- |
| `demo.py` | Everything: data generation, the two scalers, the three transforms, the histogram grid, and the skewness/range tables. |
| `requirements.txt` | numpy, scipy, matplotlib. |

(Single-file demo — no architecture diagram needed.)

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Output: `scaling_vs_transforms.png` (gitignored) plus the console tables.
Takeaway to keep: *scaling answers "what units?", transformation answers
"what shape?"* — they solve different problems and are not interchangeable.
