# svm_scratch.py - A linear SVM from scratch with gradient descent (Chapter 8, Lab 8.5)
# We minimise   1/2 ||w||^2 + C * sum( max(0, 1 - y_i (w . x_i + b)) )      labels y in {-1, +1}
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class LinearSVM:
    def __init__(self, C=1.0, learning_rate=0.001, epochs=2000):
        self.C, self.lr, self.epochs = C, learning_rate, epochs

    def fit(self, X, y):
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        for _ in range(self.epochs):
            inside = y * (X @ self.w + self.b) < 1          # points inside the margin (or wrong side)
            grad_w = self.w - self.C * (y[inside, None] * X[inside]).sum(axis=0)
            grad_b = -self.C * y[inside].sum()
            self.w -= self.lr * grad_w                      # gradient descent step
            self.b -= self.lr * grad_b
        return self

    def predict(self, X):
        return np.sign(X @ self.w + self.b)                 # which side of the line


if __name__ == "__main__":
    X, y = make_blobs(n_samples=200, centers=2, cluster_std=1.5, random_state=6)
    X, y = StandardScaler().fit_transform(X), np.where(y == 0, -1, 1)

    ours = LinearSVM(C=1.0).fit(X, y)
    sk = SVC(kernel="linear", C=1.0).fit(X, y)
    print("w, b  ours:   ", ours.w.round(3), round(ours.b, 3))
    print("w, b  sklearn:", sk.coef_[0].round(3), round(sk.intercept_[0], 3))
    print("accuracy  ours:", np.mean(ours.predict(X) == y), " sklearn:", sk.score(X, y))
