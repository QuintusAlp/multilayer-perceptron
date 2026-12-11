"""Train the multilayer perceptron, save it, and show the learning curves.

To try another network or other hyperparameters, edit the layers and the
fit() arguments in main(), then run:
    uv run src/train.py
"""

from multilayer_perceptron import Layer, Model
from multilayer_perceptron.functions import one_hot
from multilayer_perceptron.plot import plot_learning_curves
from multilayer_perceptron.process_data import FEATURES, encode_labels, load_data

TRAIN_PATH = "data/train.csv"
VALID_PATH = "data/valid.csv"
MODEL_PATH = "models/model.npz"
CURVES_PATH = "models/model.png"


def load_xy(path: str):
    """Read a CSV and return X (raw features) and Y (one-hot labels: B -> [1, 0], M -> [0, 1])."""
    data = load_data(path)
    X = data[FEATURES].to_numpy()
    Y = one_hot(encode_labels(data).to_numpy())
    return X, Y


def main() -> None:
    X_train, Y_train = load_xy(TRAIN_PATH)
    X_valid, Y_valid = load_xy(VALID_PATH)
    print("x_train shape :", X_train.shape)  # expect (454, 30)
    print("x_valid shape :", X_valid.shape)  # expect (115, 30)

    model = Model(
        n_inputs=X_train.shape[1],  # 30 features
        layers=[
            Layer(24, activation="sigmoid", weights_initializer="heUniform"),
            Layer(24, activation="sigmoid", weights_initializer="heUniform"),
            Layer(2, activation="softmax", weights_initializer="xavierUniform"),
        ],
    )

    history = model.fit(
        X_train,
        Y_train,
        X_valid,
        Y_valid,
        epochs=84,
        batch_size=8,
        learning_rate=0.0314,
    )

    # for comparison: same network, but a learning rate 30x too small.
    # Each gradient step is tiny, so after 84 epochs it is still far from the minimum.
    print("\n--- comparison model: learning_rate 0.001 ---")
    slow_model = Model(
        n_inputs=X_train.shape[1],
        layers=[
            Layer(24, activation="sigmoid", weights_initializer="heUniform"),
            Layer(24, activation="sigmoid", weights_initializer="heUniform"),
            Layer(2, activation="softmax", weights_initializer="xavierUniform"),
        ],
    )
    slow_history = slow_model.fit(
        X_train,
        Y_train,
        X_valid,
        Y_valid,
        epochs=84,
        batch_size=8,
        learning_rate=0.001,
    )

    print(f"> saving model '{MODEL_PATH}' to disk...")
    model.save(MODEL_PATH)  # only the good model is saved

    plot_learning_curves(
        {"lr 0.0314": history, "lr 0.001": slow_history},
        path=CURVES_PATH,
    )


if __name__ == "__main__":
    main()
