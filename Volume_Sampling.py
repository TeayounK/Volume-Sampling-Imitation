from sklearn.datasets import fetch_california_housing


def load_california_housing():
    """Load the California housing regression dataset as pandas objects."""
    housing = fetch_california_housing(as_frame=True)
    return housing.data, housing.target


if __name__ == "__main__":
    features, target = load_california_housing()
    print(f"Features shape: {features.shape}")
    print(f"Target shape: {target.shape}")
