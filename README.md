# Volume-Sampling-Imitation
Trying to reproduce the results from the paper called, "Reverse Iterative Volume Sampling for Linear Regression" by Dereziński and Warmuth (2018)

`Volume_Sampling.py` provides loaders for the California housing, cpusmall,
and Abalone regression datasets. The loaders return feature data as a pandas
DataFrame and targets as a pandas Series:

```python
from Volume_Sampling import load_abalone, load_california_housing, load_cpusmall

housing_features, housing_target = load_california_housing()
cpusmall_features, cpusmall_target = load_cpusmall()
abalone_features, abalone_target = load_abalone()
```

Running `python Volume_Sampling.py` loads all three datasets, benchmarks the
sampling methods, compares regression losses across sample sizes, and displays
a three-panel plot. The cpusmall dataset is downloaded from LIBSVM and Abalone
from the UCI Machine Learning Repository; California housing may also need to
be downloaded by scikit-learn on its first use. Dataset loading therefore
requires an internet connection unless the data is already cached.
Abalone's categorical `sex` feature is one-hot encoded.

## Functions

### Dataset loaders

All three loaders return a pair `(features, target)`, where `features` is a
pandas DataFrame and `target` is a pandas Series. These loaders need an internet
connection when called.

- `load_california_housing()` fetches the California housing regression
  dataset through scikit-learn and returns its eight numeric features and
  median-house-value target.
- `load_cpusmall()` fetches the cpusmall regression dataset in LIBSVM format.
  It converts its sparse feature matrix to a DataFrame and names the columns
  `feature_1`, `feature_2`, and so on.
- `load_abalone()` fetches the UCI Abalone dataset. It uses the number of
  rings as the target and one-hot encodes the categorical `sex` feature so
  every feature column is numeric.

### Sampling and experiment functions

The sampling methods operate on a two-dimensional NumPy feature matrix.
Sampling is random, so results can differ between calls.

- `Naive_Leverage_Scores_Sampling(features, sample_size)` repeatedly computes
  row leverage scores from an SVD and draws `sample_size` row indices with
  replacement, proportionally to those scores. It returns the indices, not
  the sampled feature rows.
- `Naive_Volume_Sampling(features, s)` repeatedly calculates the probability
  of removing each row using the inverse of the current Gram matrix
  (`features.T @ features`), then removes one sampled row per iteration. It
  returns the remaining feature rows as a NumPy array.
- `RegVol(X, s, lamb)` performs regularized volume sampling by iteratively
  removing rows using probabilities updated from the regularized inverse
  Gram matrix (`X.T @ X + lamb * I`). It returns a list of retained row
  indices into the input `X`.
- `FastRegVol(X, s, lamb)` uses rejection sampling to remove rows more
  quickly, then uses `RegVol` when further reduction is needed. It also
  returns the retained row indices into the input `X`.
- `Runtime_Comparison(X, lamb, repeats=5)` measures the median runtime of
  `RegVol`, `FastRegVol`, and leverage-score sampling over the requested
  number of repeats.
- `Loss_Comparison(X, y, lamb, sample_sizes, trials=20)` compares ridge
  regression mean-squared losses for volume sampling and leverage-score
  sampling on the given sample sizes.

Here, `s` (or `sample_size`) is the requested number of rows and `lamb` is the
regularization parameter used by the regularized methods. The script's main
block runs each runtime comparison five times, then runs the loss comparisons
for 20 trials on each dataset. It prints a median-runtime table and opens a
plot comparing the average regression losses (with standard-error bands).

Finally, the specific experiment and reconstruction of the experiment from the paper, including all the visualizations can be found in "Math_510_project_simulation.ipynb"