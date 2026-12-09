from urllib.request import urlopen
import numpy as np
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


def load_abalone():
    """Load the Abalone regression dataset as pandas objects."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
    columns = [
        "sex",
        "length",
        "diameter",
        "height",
        "whole_weight",
        "shucked_weight",
        "viscera_weight",
        "shell_weight",
        "rings",
    ]
    with urlopen(url, timeout=30) as dataset_file:
        data = pd.read_csv(dataset_file, header=None, names=columns)

    features = pd.get_dummies(data.drop(columns="rings"), columns=["sex"], dtype=float)
    return features, data["rings"]


def Naive_Leverage_Scores_Sampling(features, sample_size):
    """Naive leverage scores sampling implementation.

    Parameters
    ----------
    features : np.array
        The input features.
    sample_size : int
        The number of samples to select.

    Returns
    -------
    np.array
        The sampled features.
    """

    S = features.copy()
    n = features.shape[0]
    for i in range(n - sample_size):
        # Compute the leverage scores
        U, _, _ = np.linalg.svd(S, full_matrices=False)
        leverage_scores = np.sum(U**2, axis=1)

        # Normalize the leverage scores to get probabilities
        probabilities = leverage_scores / np.sum(leverage_scores)

        # Sample an index based on the probabilities
        sampled_index = np.random.choice(n, p=probabilities)

        # Remove the sampled row from S
        S = np.delete(S, sampled_index, axis=0)
        n -= 1

    return S

def Naive_Volume_Sampling(features, s):
    """Naive volume sampling implementation.

    Parameters
    ----------
    features : np.array
        The input features.
    s : int
        The number of samples to select.

    Returns
    -------
    np.array
        The sampled features.
    """

    S = features.copy()
    n = features.shape[0]
    d = features.shape[1]
    for i in range(n - s):
        # Compute the determinants of the submatrices
        inv_STS = np.linalg.inv(S.T @ S)
        probabilities = np.array([1- S[j].T @ inv_STS @ S[j] for j in range(n)])/(n-d)

        # Check if the sum of probabilities is less than 1
        if abs(np.sum(probabilities) - 1) > 1e-6:
            raise ValueError("The sum of probabilities is less than 1. Check the input features and sample size.")

        # Sample an index based on the probabilities
        sampled_index = np.random.choice(n, p=probabilities)

        # Remove the sampled row from S
        S = np.delete(S, sampled_index, axis=0)
        n -= 1

    return S

def RegVol(X, s, lamb):
    '''
    Regularized volume sampling implementation.
    
    Parameters
    ----------
    X : np.array
        The input features.
    s : int
        The number of samples to select.
    lamb : float
        The regularization parameter.

    Returns
    -------
    np.array
        The indices of the sampled features.
    '''
    X = np.asarray(X)
    n, d = X.shape

    Z = X.T @ X + lamb * np.identity(d)
    Z = np.linalg.inv(Z)

    prob_h = []
    for i in range(n):
        prob_h.append(1 - X[i].T @ Z @ X[i])

    prob_h = np.array(prob_h)
    S = list(range(n))

    while len(S) > s:
        p = prob_h[S] / np.sum(prob_h[S])
        i = np.random.choice(S, p=p)
        S.remove(i)
        v = Z @ X[i] / np.sqrt(prob_h[i])
        for j in S:
            prob_h[j] = prob_h[j] - (X[j].T @ v)**2
        Z = Z + np.outer(v, v)

    return np.array(S)

def FastRegVol(X, s, lamb):
    '''
    Fast regularized volume sampling implementation.
    
    Parameters
    ----------
    X : np.array
        The input features.
    s : int
        The number of samples to select.
    lamb : float
        The regularization parameter.

    Returns
    -------
    np.array
        The indices of the sampled features.
    '''
    X = np.asarray(X)
    n, d = X.shape

    Z = X.T @ X + lamb * np.identity(d)
    Z = np.linalg.inv(Z)

    S = list(range(n))

    while len(S) > max(s, 2*d):
        while True:
            i = np.random.choice(S)
            h_i = 1 - X[i].T @ Z @ X[i]
            A = np.random.binomial(1, np.clip(h_i, 0, 1))
            if A == 1:
                break

        S.remove(i)
        v = Z @ X[i] / np.sqrt(h_i)
        Z = Z + np.outer(v, v)
    if s < 2*d:
        indices = RegVol(X[S], s, lamb)
        S = [S[i] for i in indices]

    return np.array(S)


if __name__ == "__main__":
    for dataset_name, load_dataset in (
        ("California housing", load_california_housing),
        ("cpusmall", load_cpusmall),
        ("Abalone", load_abalone),
    ):
        features, target = load_dataset()
        print(f"{dataset_name} features shape: {features.shape}")
        print(f"{dataset_name} target shape: {target.shape}")

        VS_sampled_features = Naive_Volume_Sampling(features.to_numpy(), s=100)
        # LS_sampled_features = Naive_Leverage_Scores_Sampling(features.to_numpy(), sample_size=100)


