"""Check backpropagation against a numerical estimate of the gradient.

For a few weights w, compare the dW computed by backprop with
    (loss(w + eps) - loss(w - eps)) / (2 * eps)
If backprop is correct, the two agree to ~1e-7 or better.
"""

import numpy as np

from multilayer_perceptron.functions import cross_entropy, one_hot
from multilayer_perceptron.layer import Layer
from multilayer_perceptron.model import Model
from multilayer_perceptron.process_data import FEATURES, encode_labels, load_data

EPS = 1e-5

train = load_data("data/train.csv")
X = train[FEATURES].to_numpy()[:16]  # a small batch is enough
Y = one_hot(encode_labels(train).to_numpy()[:16])

model = Model(
    n_inputs=X.shape[1],
    layers=[
        Layer(24, activation="sigmoid"),
        Layer(24, activation="sigmoid"),
        Layer(2, activation="softmax", weights_initializer="xavierUniform"),
    ],
)
model.fit_normalizer(X)
X = model.normalize(X)

# backprop gradients
P = model.forward(X)
model.backward(P, Y)

rng = np.random.default_rng(0)
worst = 0.0
for i, layer in enumerate(model.layers):
    for name, param, grad in (("W", layer.weight, layer.dW), ("b", layer.bias, layer.db)):
        assert grad.shape == param.shape, f"layer {i} d{name} shape {grad.shape} != {param.shape}"
        for _ in range(5):  # 5 random entries per parameter
            idx = tuple(int(rng.integers(s)) for s in param.shape)
            original = param[idx]
            param[idx] = original + EPS
            loss_plus = cross_entropy(model.forward(X), Y)
            param[idx] = original - EPS
            loss_minus = cross_entropy(model.forward(X), Y)
            param[idx] = original  # put it back

            numeric = (loss_plus - loss_minus) / (2 * EPS)
            analytic = grad[idx]
            rel = abs(numeric - analytic) / max(abs(numeric) + abs(analytic), 1e-12)
            worst = max(worst, rel)
            print(f"layer {i} {name}{list(idx)}: backprop {analytic:+.8f}  numeric {numeric:+.8f}  rel.err {rel:.1e}")

print(f"\nworst relative error: {worst:.1e} ->", "OK ✅" if worst < 1e-6 else "PROBLEM ❌")
