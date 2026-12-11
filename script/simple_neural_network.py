"""
Le réseau de neurones le plus simple possible, avec NumPy uniquement.

Problème : apprendre le XOR (un classique, car une seule couche n'y arrive pas).
    0 XOR 0 = 0
    0 XOR 1 = 1
    1 XOR 0 = 1
    1 XOR 1 = 0

Architecture : 2 entrées -> 4 neurones cachés -> 1 neurone de sortie
"""

import numpy as np

np.random.seed(42)  # pour avoir toujours le même résultat

# ---------------------------------------------------------------
# 1. Les données
# ---------------------------------------------------------------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # entrées, shape (4, 2)

y = np.array([[0], [1], [1], [0]])  # sorties attendues, shape (4, 1)

# ---------------------------------------------------------------
# 2. Les paramètres (ce que le réseau va "apprendre")
# ---------------------------------------------------------------
W1 = np.random.randn(2, 4)  # poids couche cachée
b1 = np.zeros((1, 4))  # biais couche cachée
W2 = np.random.randn(4, 1)  # poids couche de sortie
b2 = np.zeros((1, 1))  # biais couche de sortie


# ---------------------------------------------------------------
# 3. Fonction d'activation : la sigmoïde écrase tout entre 0 et 1
# ---------------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivee(a):
    # a = sigmoid(z) déjà calculé ; la dérivée vaut a * (1 - a)
    return a * (1 - a)


# ---------------------------------------------------------------
# 4. Entraînement
# ---------------------------------------------------------------
learning_rate = 0.5
epochs = 10000

for epoch in range(epochs):
    # --- Forward pass : on calcule la prédiction ---
    z1 = X @ W1 + b1  # combinaison linéaire
    a1 = sigmoid(z1)  # activation couche cachée
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)  # prédiction finale

    # --- Erreur (MSE : moyenne des écarts au carré) ---
    erreur = a2 - y
    loss = np.mean(erreur**2)

    # --- Backward pass : on calcule les gradients (règle de la chaîne) ---
    # Sortie
    d_z2 = erreur * sigmoid_derivee(a2)  # (4, 1)
    d_W2 = a1.T @ d_z2  # (4, 1)
    d_b2 = d_z2.sum(axis=0, keepdims=True)  # (1, 1)

    # Couche cachée (on "remonte" l'erreur à travers W2)
    d_a1 = d_z2 @ W2.T  # (4, 4)
    d_z1 = d_a1 * sigmoid_derivee(a1)  # (4, 4)
    d_W1 = X.T @ d_z1  # (2, 4)
    d_b1 = d_z1.sum(axis=0, keepdims=True)  # (1, 4)

    # --- Descente de gradient : on bouge les paramètres contre le gradient ---
    W2 -= learning_rate * d_W2
    b2 -= learning_rate * d_b2
    W1 -= learning_rate * d_W1
    b1 -= learning_rate * d_b1

    if epoch % 1000 == 0:
        print(f"epoch {epoch:5d} | loss = {loss:.5f}")

# ---------------------------------------------------------------
# 5. Résultat
# ---------------------------------------------------------------
print("\nPrédictions finales :")
for entree, pred, attendu in zip(X, a2, y):
    print(f"  {entree} -> {pred[0]:.3f}  (attendu : {attendu[0]})")
