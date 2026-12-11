"""Load the trained model, predict a dataset, and evaluate the predictions.

To evaluate another model or dataset, edit the paths below, then run:
    uv run src/predict.py
"""

import numpy as np

from multilayer_perceptron import Model
from multilayer_perceptron.functions import binary_cross_entropy
from multilayer_perceptron.process_data import FEATURES, encode_labels, load_data

MODEL_PATH = "models/model.npz"
DATA_PATH = "data/valid.csv"


def main() -> None:
    model = Model.load(MODEL_PATH)
    data = load_data(DATA_PATH)
    X = data[FEATURES].to_numpy()  # raw: predict() normalises with the TRAIN mean/std
    y = encode_labels(data).to_numpy()  # true labels: 1 = M, 0 = B
    print(f"> model '{MODEL_PATH}', dataset '{DATA_PATH}': {X.shape[0]} examples")

    P = model.predict(X)  # one row per tumour: [P(B), P(M)]
    p_malignant = P[:, 1]
    predicted = P.argmax(axis=1)  # the most probable class: 1 = M, 0 = B

    print(f"binary cross-entropy: {binary_cross_entropy(p_malignant, y):.4f}")
    print(f"accuracy            : {np.mean(predicted == y):.4f}")


if __name__ == "__main__":
    main()
