from urllib.request import urlopen

import pandas as pd
from sklearn.datasets import fetch_california_housing, load_svmlight_file


def load_california_housing():
    """Load the California housing regression dataset as pandas objects."""
    housing = fetch_california_housing(as_frame=True)
    return housing.data, housing.target


def load_cpusmall():
    """Load the cpusmall regression dataset as pandas objects."""
    url = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression/cpusmall"
    with urlopen(url, timeout=30) as dataset_file:
        features, target = load_svmlight_file(dataset_file)

    feature_names = [f"feature_{index}" for index in range(1, features.shape[1] + 1)]
    return (
        pd.DataFrame(features.toarray(), columns=feature_names),
        pd.Series(target, name="target"),
    )


if __name__ == "__main__":
    for dataset_name, load_dataset in (
        ("California housing", load_california_housing),
        ("cpusmall", load_cpusmall),
    ):
        features, target = load_dataset()
        print(f"{dataset_name} features shape: {features.shape}")
        print(f"{dataset_name} target shape: {target.shape}")
