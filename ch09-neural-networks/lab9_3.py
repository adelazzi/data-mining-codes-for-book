# lab9_3.py - Overfitting and regularisation on digits 0 and 1 (Lab 9.3)
# Uses scikit-learn's small built-in digits (8x8 MNIST-like images, no download).
# Dropout needs Keras or PyTorch; here we use the L2 penalty (alpha) and early stopping.
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True)
X, y = X[y < 2] / 16, y[y < 2]                          # keep digits 0 and 1
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=60, random_state=0)

# 10% wrong labels in the small training set make overfitting easy to see
flip = np.random.default_rng(0).choice(60, 6, replace=False)
y_train[flip] = 1 - y_train[flip]

models = {
    "5 neurons": MLPClassifier((5,), max_iter=3000, random_state=0),
    "500 neurons": MLPClassifier((500,), max_iter=3000, random_state=0),
    "500 neurons + L2 (alpha=1)": MLPClassifier((500,), alpha=1.0, max_iter=3000, random_state=0),
    "500 neurons + early stopping": MLPClassifier((500,), early_stopping=True, validation_fraction=0.2,
                                                  max_iter=3000, random_state=0),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name:<30} train {model.score(X_train, y_train):.3f}   test {model.score(X_test, y_test):.3f}")
# the big network memorises the wrong labels (train 1.0); regularisation generalises better
