import numpy as np

from multilayer_perceptron.functions import ACTIVATIONS


class Layer:
    def __init__(
        self, n_neurons, activation="sigmoid", weights_initializer="heUniform"
    ):
        self.n_neurons = n_neurons
        self.activation = activation
        self.weights_initializer = weights_initializer
        self.weight = None  # created later, by initiate()
        self.bias = None

    def initiate(self, n_inputs, rng):
        """Create W and b, once the number of inputs is known."""
        if self.weights_initializer == "heUniform":
            limit = np.sqrt(6 / n_inputs)
        elif self.weights_initializer == "xavierUniform":
            limit = np.sqrt(6 / (n_inputs + self.n_neurons))
        else:
            raise ValueError(f"Unknown initializer: {self.weights_initializer}")

        self.weight = rng.uniform(-limit, limit, size=(n_inputs, self.n_neurons))
        self.bias = np.zeros(self.n_neurons)

    def forward(self, X):
        """Compute the layer output: activation(X @ W + b)."""
        self.input = X  # kept for backpropagation
        z = X @ self.weight + self.bias
        self.output = ACTIVATIONS[self.activation](z)  # kept for backpropagation
        return self.output

    def backward(self, dZ):
        """Given dZ = dLoss/dZ for this layer, compute the gradients of W and b,
        and return dA_prev = dLoss/d(input), the gradient to send to the previous layer."""
        self.dW = self.input.T @ dZ  # (n_inputs, n_neurons): same shape as W
        self.db = dZ.sum(axis=0)  # (n_neurons,): same shape as b
        return dZ @ self.weight.T  # (batch, n_inputs): uses W BEFORE any update

    def update(self, lr):
        self.weight -= lr * self.dW
        self.bias -= lr * self.db
