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
