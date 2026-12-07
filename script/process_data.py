import pandas as pd

MEASUREMENTS = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]
STATS = ["mean", "se", "worst"]
FEATURES = [f"{m}_{s}" for s in STATS for m in MEASUREMENTS]
COLUMNS = ["id", "diagnosis"] + FEATURES


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, header=None, names=COLUMNS)


def encode_labels(data: pd.DataFrame) -> pd.Series:
    """Turn the diagnosis column into numbers: M (malignant) -> 1, B (benign) -> 0."""
    return (data["diagnosis"] == "M").astype(int)


if __name__ == "__main__":
    data = load_data("data/data.csv")
    print(data.shape)
    print(data.head())
    data.info()
