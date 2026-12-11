<div align="center">

# Multilayer Perceptron

**A neural network written from scratch with NumPy, trained to tell malignant breast tumours from benign ones.**

No machine-learning library: feedforward, backpropagation and gradient descent are all implemented by hand.

`99.1 %` validation accuracy · `0.0505` validation loss · 2 hidden layers · 84 epochs

</div>

---

## Contents

- [Quick start](#quick-start)
- [The dataset](#the-dataset)
- [The network](#the-network)
- [How it learns](#how-it-learns)
- [Results](#results)
- [Project structure](#project-structure)
- [Saved model format](#saved-model-format)
- [Exploration and teaching scripts](#exploration-and-teaching-scripts)

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 or newer (uv installs the right version and the dependencies by itself).

```bash
# 1. split the dataset into a training and a validation set
uv run src/prepare_data.py

# 2. train the network, save it, and show the learning curves
uv run src/train.py

# 3. load the saved network and evaluate it on the validation set
uv run src/predict.py
```

Training prints the metrics of every epoch:

```
x_train shape : (454, 30)
x_valid shape : (115, 30)
epoch 01/84 - loss: 0.5511 - val_loss: 0.5473 - acc: 0.6454 - val_acc: 0.6435
...
epoch 84/84 - loss: 0.0528 - val_loss: 0.0505 - acc: 0.9846 - val_acc: 0.9913
> saving model 'models/model.npz' to disk...
```

Prediction loads that file and evaluates it:

```
> model 'models/model.npz', dataset 'data/valid.csv': 115 examples
binary cross-entropy: 0.0505
accuracy            : 0.9913
```

---

## The dataset

[Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): 569 tumours, each described by 30 measurements of the cell nuclei in a fine-needle aspiration image.

| | Rows | Benign (B) | Malignant (M) |
|---|---:|---:|---:|
| `data/data.csv` | 569 | 357 | 212 |
| `data/train.csv` | 454 | 285 | 169 |
| `data/valid.csv` | 115 | 72 | 43 |

The 30 features are 10 measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each given 3 times: mean, standard error and worst value.

**Split.** `prepare_data.py` splits each class separately (80 % / 20 %), so both sets keep the same proportion of malignant tumours (about 37 %). The seeds are fixed: the split is identical on every run.

**Normalisation.** The features have very different scales (an area in the hundreds, a smoothness around 0.1). Each one is standardised to mean 0 and standard deviation 1, with the mean and standard deviation of the **training set only**: the validation set must stay unseen.

---

## The network

```mermaid
flowchart LR
    I["Input<br/>30 features"] --> H1["Hidden layer 1<br/>24 neurons · sigmoid"]
    H1 --> H2["Hidden layer 2<br/>24 neurons · sigmoid"]
    H2 --> O["Output<br/>2 neurons · softmax"]
    O --> P["P(benign), P(malignant)"]
```

The softmax turns the two outputs into probabilities that sum to 1. The prediction is the most probable class.

The network is defined in `src/train.py`; to try another one, edit the layers and the training settings there:

```python
model = Model(
    n_inputs=X_train.shape[1],  # 30 features
    layers=[
        Layer(24, activation="sigmoid", weights_initializer="heUniform"),
        Layer(24, activation="sigmoid", weights_initializer="heUniform"),
        Layer(2, activation="softmax", weights_initializer="xavierUniform"),
    ],
)

history = model.fit(X_train, Y_train, X_valid, Y_valid,
                    epochs=84, batch_size=8, learning_rate=0.0314)
```

Add or remove hidden layers freely. The last layer must stay a 2-neuron softmax: backpropagation assumes a softmax output with a cross-entropy loss.

---

## How it learns

### 1. Feedforward

Each layer takes the output of the previous one, $A_{prev}$, and computes:

$$Z = A_{prev} W + b \qquad A = \text{activation}(Z)$$

| Activation | Formula | Used in |
|---|---|---|
| sigmoid | $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ | hidden layers |
| softmax | $\text{softmax}(z)_i = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | output layer |

### 2. Loss

How wrong the network is, measured by the categorical cross-entropy over the $N$ examples of a batch:

$$L = -\frac{1}{N} \sum_{n=1}^{N} \sum_{k} Y_{nk} \log P_{nk}$$

$Y$ holds the true labels in one-hot form (B → `[1, 0]`, M → `[0, 1]`) and $P$ the predicted probabilities. Only the probability given to the true class counts: the closer it is to 1, the smaller the loss.

### 3. Backpropagation

The chain rule gives the gradient of the loss with respect to every weight, from the last layer back to the first.

| Step | Formula |
|---|---|
| Output layer (softmax + cross-entropy) | $dZ = \dfrac{P - Y}{N}$ |
| Gradients of a layer | $dW = A_{prev}^T \, dZ \qquad db = \sum_n dZ_n$ |
| Gradient sent to the previous layer | $dA_{prev} = dZ \, W^T$ |
| Back through a sigmoid | $dZ = dA \odot A (1 - A)$ |

### 4. Gradient descent

Every weight takes a small step against its gradient, the direction in which the loss decreases fastest:

$$W \leftarrow W - \eta \, dW \qquad b \leftarrow b - \eta \, db$$

$\eta$ is the learning rate. Training uses **mini-batches** of 8 examples, reshuffled at every epoch, so the weights are updated 57 times per epoch.

### Weight initialisation

The starting weights are drawn at random, uniformly in $[-\text{limit}, \text{limit}]$. Too large, and the sigmoids saturate; all equal, and the neurons of a layer stay identical forever.

| Initialiser | Limit |
|---|---|
| He uniform | $\sqrt{6 / n_{in}}$ |
| Xavier uniform | $\sqrt{6 / (n_{in} + n_{out})}$ |

---

## Results

`train.py` trains the network above, then the same network with a learning rate 30 times smaller, and draws both on the same graphs (dashed: train, solid: validation).

![Learning curves](docs/learning_curves.png)

| Learning rate | Loss | Val. loss | Accuracy | Val. accuracy |
|---|---:|---:|---:|---:|
| **0.0314** | **0.0528** | **0.0505** | **98.5 %** | **99.1 %** |
| 0.001 | 0.4093 | 0.4003 | 89.7 % | 93.9 % |

- **The two curves of each model stay together:** the network does as well on tumours it has never seen as on the training set, so it is not overfitting.
- **With steps 30 times smaller, learning is much slower:** after 84 epochs the second model is still far from the minimum, and its loss is still dropping.
- **Accuracy alone can mislead:** 93.9 % looks decent, but a loss of 0.40 shows the second model is still very unsure of its answers.

On the validation set, the main model makes a single error out of 115: a malignant tumour predicted benign.

---

## Project structure

```
multilayer-perceptron/
├── data/
│   ├── data.csv                # the dataset
│   ├── train.csv               # generated by prepare_data.py
│   └── valid.csv               # generated by prepare_data.py
├── src/
│   ├── prepare_data.py         # program 1: train/validation split
│   ├── train.py                # program 2: training
│   ├── predict.py              # program 3: prediction and evaluation
│   └── multilayer_perceptron/  # the library
│       ├── model.py            # Model: fit, predict, save, load
│       ├── layer.py            # Layer: initialisation, forward, backward, update
│       ├── functions.py        # activations, losses, accuracy
│       ├── process_data.py     # CSV loading, feature names, labels
│       └── plot.py             # learning curves
├── script/                     # exploration and checks
├── models/                     # saved models and curves (generated)
└── docs/                       # images for this README
```

The library knows nothing about files or settings; the three programs in `src/` use it.

---

## Saved model format

`models/model.npz` holds everything needed to predict, and nothing more:

| Array | Content |
|---|---|
| `weight_0`, `bias_0`, ... | the weights and biases of each layer (the layer sizes are their shapes) |
| `activations` | the activation of each layer |
| `initializers` | the initialiser of each layer, to rebuild it exactly as declared |
| `mean`, `std` | the training-set normalisation, applied to any new data |

It is a plain NumPy archive (no `pickle`), rebuilt by `Model.load()`:

```python
from multilayer_perceptron import Model

model = Model.load("models/model.npz")
P = model.predict(X)  # raw features in, [P(benign), P(malignant)] out
```

---

## Exploration and teaching scripts

| Script | What it does |
|---|---|
| `uv run script/explore_data.py` | class balance, mean of each feature per class, correlation with the diagnosis |
| `uv run script/graphic.py` | histograms of every feature per class, and the correlation heatmap |
| `uv run script/simple_neural_network.py` | the smallest possible network (2 → 4 → 1), learning XOR in a few lines: feedforward, backpropagation and gradient descent with nothing else around them |
