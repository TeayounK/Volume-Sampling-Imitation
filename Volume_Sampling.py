from urllib.request import urlopen
import numpy as np
import pandas as pd
import time
from sklearn.datasets import fetch_california_housing, load_svmlight_file
from matplotlib import pyplot as plt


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

def Leverage_Scores(X):
        X = np.asarray(X)

        U, _, _ = np.linalg.svd(X, full_matrices=False)
        leverage_scores = np.sum(U**2, axis=1)

        probabilities = leverage_scores / np.sum(leverage_scores)

        return probabilities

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
    
    X = np.asarray(features)
    n = X.shape[0]

    probabilities = Leverage_Scores(X)

    S = np.random.choice(
        n, size=sample_size, replace=True, p=probabilities
    )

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

###############################################
#          Functions for Experiment           #
###############################################

def Runtime_Comparison(X, lamb, repeats=5):
    s = X.shape[1]
    times = np.empty((repeats, 3))

    for i in range(repeats):
        start = time.perf_counter()
        RegVol(X, s, lamb)
        times[i, 0] = time.perf_counter() - start
        print("RegVol done")

        start = time.perf_counter()
        FastRegVol(X, s, lamb)
        times[i, 1] = time.perf_counter() - start
        print("FastRegVol done")

        start = time.perf_counter()
        Naive_Leverage_Scores_Sampling(X, s)
        times[i, 2] = time.perf_counter() - start
        print("Leverage Scores Sampling done")

    return np.median(times, axis=0)


def Ridge_Regression(X, y, lamb):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    d = s / (s**2 + lamb)
    w = Vt.T @ (d * (U.T @ y))
    return w


def Average_Loss(X, y, w):
    return np.mean((X @ w - y)**2)

def Loss_Comparison(X, y, lamb, sample_sizes, trials=20):
    n, d = X.shape

    p = Leverage_Scores(X)

    volume_losses = np.zeros((trials, len(sample_sizes)))
    leverage_losses = np.zeros((trials, len(sample_sizes)))

    for k in range(trials):

        S_volume = np.arange(n)
        lss_draws = np.random.choice(n, size=max(sample_sizes), replace=True, p=p)

        for j in reversed(range(len(sample_sizes))):

            s = sample_sizes[j]

            # Volume Sampling
            S = FastRegVol(X[S_volume], s, lamb)
            S_volume = S_volume[S]

            X_S = X[S_volume]
            y_S = y[S_volume]

            w = Ridge_Regression(X_S, y_S, lamb)

            volume_losses[k, j] = Average_Loss(X, y, w)

            # Leverage Score Sampling
            S = lss_draws[:s]

            scale = 1 / np.sqrt(s * p[S])

            X_S = X[S] * scale[:, None]
            y_S = y[S] * scale

            w_lss = Ridge_Regression(X_S, y_S, lamb)

            leverage_losses[k, j] = Average_Loss(X, y, w_lss)

    return volume_losses, leverage_losses

def Plot_Loss(ax, s, volume, leverage, name, lamb):

    volume_mean = np.mean(volume, axis=0)
    leverage_mean = np.mean(leverage, axis=0)

    volume_se = np.std(volume, axis=0, ddof=1) / np.sqrt(len(volume))
    leverage_se = np.std(leverage, axis=0, ddof=1) / np.sqrt(len(leverage))

    ax.plot(s, volume_mean, "b--", label="Volume Sampling")
    ax.plot(s, leverage_mean, "r-", label="Leverage Scores")

    ax.fill_between(
        s,
        volume_mean - volume_se,
        volume_mean + volume_se,
        color="blue", alpha=0.15
    )

    ax.fill_between(
        s,
        leverage_mean - leverage_se,
        leverage_mean + leverage_se,
        color="red", alpha=0.15
    )

    ax.set_title(f"{name} ($\\lambda$={lamb:.2f})")
    ax.set_xlabel("Subset Size s")
    ax.set_ylabel("Average Loss")
    ax.legend()


if __name__ == "__main__":
    X_housing, y_housing = load_california_housing()
    X_housing = np.asarray(X_housing, dtype=float)
    y_housing = np.asarray(y_housing, dtype=float)

    X_cpu, y_cpu = load_cpusmall()
    X_cpu = np.asarray(X_cpu, dtype=float)
    y_cpu = np.asarray(y_cpu, dtype=float)

    X_abalone, y_abalone = load_abalone()
    X_abalone = np.asarray(X_abalone, dtype=float)
    y_abalone = np.asarray(y_abalone, dtype=float)
    
    lambda_cadata = 10.0
    lambda_msd = 10.0
    lambda_cpusmall = 1000.0
    lambda_abalone = 0.02

    np.random.seed(42)

    print("Running California housing...")
    housing_time = Runtime_Comparison(X_housing, lambda_cadata)

    print("Running cpusmall...")
    cpu_time = Runtime_Comparison(X_cpu, lambda_cpusmall)

    print("Running abalone...")
    abalone_time = Runtime_Comparison(X_abalone, lambda_abalone)

    table1 = pd.DataFrame(
        [
            ["California housing", X_housing.shape, *housing_time],
            ["cpusmall", X_cpu.shape, *cpu_time],
            ["abalone", X_abalone.shape, *abalone_time],
        ],
        columns=["Dataset", "n x d", "RegVol", "FastRegVol", "LSS"],
    )

    print("Table 1: Median Runtime over 5 Runs (seconds)")
    print(table1.round(4))

    print()


    np.random.seed(42)

    trials = 20

    s_housing = np.arange(9, 28)
    s_cpu = np.arange(13, 61)
    s_abalone = np.arange(9, 61)


    # California housing
    volume_housing, leverage_housing = Loss_Comparison(
        X_housing, y_housing, lambda_cadata, s_housing, trials
    )

    # cpusmall
    volume_cpu, leverage_cpu = Loss_Comparison(
        X_cpu, y_cpu, lambda_cpusmall, s_cpu, trials
    )

    # abalone
    volume_abalone, leverage_abalone = Loss_Comparison(
        X_abalone, y_abalone, lambda_abalone, s_abalone, trials
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    Plot_Loss(
        axes[0], s_housing,
        volume_housing, leverage_housing,
        "California housing", lambda_cadata
    )

    Plot_Loss(
        axes[1], s_cpu,
        volume_cpu, leverage_cpu,
        "cpusmall", lambda_cpusmall
    )

    Plot_Loss(
        axes[2], s_abalone,
        volume_abalone, leverage_abalone,
        "abalone", lambda_abalone
    )


    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(10, 10), useMathText=True, useOffset=False)
    axes[0].set_ylim(0.5e10, 4e10)
    axes[1].set_ylim(300, 1600)
    axes[1].set_yticks([500, 1000, 1500])
    axes[2].set_ylim(5, 16)

    plt.tight_layout()
    plt.show()



