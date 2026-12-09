import numpy as np


# activations
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivee(a):
    return a * (1 - a)


def softmax(z):
    exp = np.exp(
        z - z.max(axis=1, keepdims=True)
    )  # subtract the row max: avoids overflow
    return exp / exp.sum(axis=1, keepdims=True)  # each row sums to 1


def sigmoid_backward(dA, a):
    """dZ from dA through a sigmoid: element by element, dZ = dA * a(1 - a)."""
    return dA * sigmoid_derivee(a)


def softmax_backward(dA, a):
    """dZ from dA through a softmax (only needed if softmax is used in a HIDDEN layer).

    Each output a_i depends on ALL the z_j of its row: da_i/dz_j = a_i * (delta_ij - a_j).
    Multiplying dA by that matrix (the Jacobian) simplifies to:
        dZ_j = a_j * (dA_j - sum_i(dA_i * a_i))
    """
    return a * (dA - np.sum(dA * a, axis=1, keepdims=True))


ACTIVATIONS = {"sigmoid": sigmoid, "softmax": softmax}
# backward of each activation: turns dA into dZ, using the OUTPUT a (already stored by forward)
DERIVATIVES = {"sigmoid": sigmoid_backward, "softmax": softmax_backward}


# labels, loss and metrics
def one_hot(y, n_classes=2):
    """Turn labels [0, 1, 1] into rows [[1, 0], [0, 1], [0, 1]]: one column per class."""
    return np.eye(n_classes)[y]


def cross_entropy(P, Y, eps=1e-15):
    """Mean loss: -log(probability given to the true class), averaged over the rows.

    P: predicted probabilities (n, n_classes), each row sums to 1 (softmax output)
    Y: one-hot true labels    (n, n_classes)
    """
    P = np.clip(P, eps, 1 - eps)  # avoid log(0) = -inf
    return -np.mean(np.sum(Y * np.log(P), axis=1))


def accuracy(P, Y):
    """Share of rows where the most probable class is the true class."""
    return np.mean(P.argmax(axis=1) == Y.argmax(axis=1))
