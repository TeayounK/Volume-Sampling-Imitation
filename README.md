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

Running `python Volume_Sampling.py` loads and prints the shapes of all three
datasets. The cpusmall dataset is downloaded from LIBSVM and Abalone from the
UCI Machine Learning Repository when their loaders run, so loading them
requires an internet connection. Abalone's categorical `sex` feature is
one-hot encoded.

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

### Sampling functions

The sampling functions operate on the feature matrix only; they do not use
the target values. Pass a two-dimensional NumPy array (for example,
`features.to_numpy()`) and a requested sample size. Sampling is random, so
results can differ between calls.

- `Naive_Leverage_Scores_Sampling(features, sample_size)` repeatedly computes
  row leverage scores from an SVD, samples a row proportionally to its
  leverage score, and removes it until `sample_size` rows remain. It returns
  the sampled feature rows as a NumPy array.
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
  returns a list of retained row indices into the input `X`.

Here, `s` (or `sample_size`) is the desired number of rows and `lamb` is the
regularization parameter used by the regularized methods. The example block
at the bottom of `Volume_Sampling.py` loads each dataset and runs
`Naive_Volume_Sampling` on its feature matrix with `s=100`.
