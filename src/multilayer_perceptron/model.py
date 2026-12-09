from pathlib import Path

import numpy as np

from multilayer_perceptron.functions import (
    DERIVATIVES,
    accuracy,
    cross_entropy,
    one_hot,
)
from multilayer_perceptron.layer import Layer
from multilayer_perceptron.process_data import FEATURES, encode_labels, load_data


class Model:
    def __init__(self, n_inputs: int, layers: list[Layer], seed: int = 42) -> None:
        self.mean = None
        self.std = None
        self.layers = layers
        self.build(n_inputs, seed)

    def build(self, n_inputs: int, seed: int) -> None:
        """Create the weights of every layer: each one receives the outputs of the previous one."""
        # one generator for the whole model: reproducible weights AND batch shuffles
        self.rng = np.random.default_rng(seed)
        for layer in self.layers:
            layer.initiate(n_inputs, self.rng)
            n_inputs = (
                layer.n_neurons
            )  # the next layer's inputs are this layer's neurons

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Feedforward: pass X through every layer in order, return the output probabilities."""
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, P: np.ndarray, Y: np.ndarray) -> None:
        """Backpropagation: compute dW and db of every layer, from the last to the first.

        P: output of forward (softmax probabilities), Y: one-hot true labels.
        Assumes the last layer is softmax and the loss is cross-entropy.
        """
        dZ = (P - Y) / len(Y)  # (1) softmax + cross-entropy: gradient at the output
        for i in reversed(range(len(self.layers))):
            dA_prev = self.layers[i].backward(dZ)  # (2) dW, db  +  (3) dA_prev
            if i > 0:  # (4) back through the previous layer's activation
                prev = self.layers[i - 1]
                dZ = DERIVATIVES[prev.activation](dA_prev, prev.output)

    def update(self, learning_rate: float) -> None:
        """Gradient descent step: move every weight against its gradient."""
        for layer in self.layers:
            layer.update(learning_rate)

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_valid: np.ndarray,
        Y_valid: np.ndarray,
        epochs: int = 70,
        batch_size: int = 8,
        learning_rate: float = 0.0314,
    ) -> dict[str, list[float]]:
        """Train with mini-batch gradient descent.

        X_*: RAW features (normalisation is learned here, on X_train only)
        Y_*: one-hot labels
        Returns the history of the metrics, one value per epoch (for the learning curves).
        """
        self.fit_normalizer(X_train)
        X_train = self.normalize(X_train)
        X_valid = self.normalize(X_valid)  # with the TRAIN mean/std

        history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
        n = len(X_train)
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(n)  # new shuffle every epoch
            for start in range(0, n, batch_size):  # last batch may be smaller
                batch = order[start : start + batch_size]
                P = self.forward(X_train[batch])
                self.backward(P, Y_train[batch])
                self.update(learning_rate)

            # metrics at the end of the epoch, on the full sets
            P_train = self.forward(X_train)
            P_valid = self.forward(X_valid)
            history["loss"].append(cross_entropy(P_train, Y_train))
            history["val_loss"].append(cross_entropy(P_valid, Y_valid))
            history["acc"].append(accuracy(P_train, Y_train))
            history["val_acc"].append(accuracy(P_valid, Y_valid))
            print(
                f"epoch {epoch:0{len(str(epochs))}d}/{epochs}"
                f" - loss: {history['loss'][-1]:.4f}"
                f" - val_loss: {history['val_loss'][-1]:.4f}"
                f" - acc: {history['acc'][-1]:.4f}"
                f" - val_acc: {history['val_acc'][-1]:.4f}"
            )
        return history

    def fit_normalizer(self, X_train: np.ndarray) -> None:
        """Learn the mean and std of each feature, on the training set only."""
        self.mean = X_train.mean(axis=0)
        self.std = X_train.std(axis=0)

    def normalize(self, X: np.ndarray) -> np.ndarray:
        """Apply the stored mean/std to any data (train, valid or new)."""
        return (X - self.mean) / self.std

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probabilities of each class, one row per example: [P(B), P(M)].

        X: RAW features (normalised here, with the mean/std learned by fit)
        """
        if self.mean is None:
            raise ValueError("Cannot predict with an untrained model: call fit() first")
        return self.forward(self.normalize(X))

    def save(self, path: str) -> None:
        """Write everything needed to predict later into one .npz file:
        the topology, the weights and biases, and the normalisation (mean/std)."""
        if self.mean is None:
            raise ValueError("Cannot save an untrained model: call fit() first")

        arrays = {
            "mean": self.mean,
            "std": self.std,
            # topology: one entry per layer (the sizes are the shapes of the weights)
            "activations": np.array([layer.activation for layer in self.layers]),
            "initializers": np.array(
                [layer.weights_initializer for layer in self.layers]
            ),
        }
        for i, layer in enumerate(self.layers):
            arrays[f"weight_{i}"] = layer.weight
            arrays[f"bias_{i}"] = layer.bias

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "Model":
        """Rebuild a trained model from a file written by save()."""
        with np.load(path) as data:
            # 1. same topology: one Layer per saved activation
            layers = [
                Layer(
                    n_neurons=data[f"weight_{i}"].shape[1],
                    activation=str(activation),
                    weights_initializer=str(initializer),
                )
                for i, (activation, initializer) in enumerate(
                    zip(data["activations"], data["initializers"])
                )
            ]
            model = cls(n_inputs=data["weight_0"].shape[0], layers=layers)

            # 2. replace the random weights by the trained ones
            for i, layer in enumerate(model.layers):
                layer.weight = data[f"weight_{i}"]
                layer.bias = data[f"bias_{i}"]

            # 3. same normalisation as during training
            model.mean = data["mean"]
            model.std = data["std"]
        return model


if __name__ == "__main__":
    train = load_data("data/train.csv")
    valid = load_data("data/valid.csv")

    X_train = train[FEATURES].to_numpy()
    X_valid = valid[FEATURES].to_numpy()
    print("X_train shape:", X_train.shape)  # expect (454, 30)
    print("X_valid shape:", X_valid.shape)  # expect (115, 30)

    model = Model(
        n_inputs=X_train.shape[1],  # 30 features
        layers=[
            Layer(24, activation="sigmoid", weights_initializer="heUniform"),
            Layer(24, activation="sigmoid", weights_initializer="heUniform"),
            Layer(2, activation="softmax", weights_initializer="xavierUniform"),
        ],
    )
    model.fit_normalizer(X_train)  # learn mean/std on train ONLY

    X_train_n = model.normalize(X_train)
    X_valid_n = model.normalize(X_valid)  # same mean/std as train!

    print(X_train_n.mean(axis=0).round(3))  # expect all ≈ 0
    print(X_train_n.std(axis=0).round(3))  # expect all ≈ 1
    print(X_valid_n.mean(axis=0).round(2))  # close to 0, but NOT exactly 0

    for i, layer in enumerate(model.layers):
        print(
            f"layer {i}: W {layer.weight.shape}, b {layer.bias.shape}, {layer.activation}"
        )

    P = model.forward(X_train_n)
    print("output shape:", P.shape)  # expect (454, 2)
    print(P[:5].round(3))  # first 5 tumours: [P(B), P(M)]
    print("all rows sum to 1:", np.allclose(P.sum(axis=1), 1))

    Y_train = one_hot(encode_labels(train).to_numpy())  # B -> [1, 0], M -> [0, 1]
    print("loss of the untrained network:", round(cross_entropy(P, Y_train), 4))

    # training: mini-batches, shuffled every epoch (the subject's example hyperparameters)
    Y_valid = one_hot(encode_labels(valid).to_numpy())
    history = model.fit(
        X_train,  # raw: fit() learns the normalisation itself
        Y_train,
        X_valid,
        Y_valid,
        epochs=84,
        batch_size=8,
        learning_rate=0.0314,
    )  # expect loss going down and val_acc well above 0.63 (always B)
