# Volume-Sampling-Imitation
Trying to reproduce the results from the paper called, "Reverse Iterative Volume Sampling for Linear Regression" by Dereziński and Warmuth (2018)

`Volume_Sampling.py` provides loaders for both California housing and the
cpusmall regression dataset. The loaders return feature data as a pandas
DataFrame and targets as a pandas Series:

```python
from Volume_Sampling import load_california_housing, load_cpusmall

housing_features, housing_target = load_california_housing()
cpusmall_features, cpusmall_target = load_cpusmall()
```

Running `python Volume_Sampling.py` loads and prints the shapes of both
datasets. The cpusmall dataset is downloaded from LIBSVM when its loader runs,
so loading it requires an internet connection.
