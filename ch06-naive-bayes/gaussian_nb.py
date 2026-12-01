# gaussian_nb.py - Gaussian Naive Bayes from scratch, for numeric features (Chapter 6)
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.prior = np.array([np.mean(y == c) for c in self.classes])          # P(class)
        self.mean = np.array([X[y == c].mean(axis=0) for c in self.classes])
        # small value added to the variances: a constant feature (variance 0) would divide by 0
        self.var = np.array([X[y == c].var(axis=0) for c in self.classes]) + 1e-9 * X.var(axis=0).max()
        return self

    def predict(self, X):
        # log P(x | class) for a normal distribution, summed over the features (naive assumption)
        diff = X[:, None, :] - self.mean                       # shape (samples, classes, features)
        log_likelihood = -0.5 * np.sum(np.log(2 * np.pi * self.var) + diff ** 2 / self.var, axis=2)
        return self.classes[np.argmax(np.log(self.prior) + log_likelihood, axis=1)]


if __name__ == "__main__":
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    ours = GaussianNaiveBayes().fit(X_train, y_train).predict(X_test)
    sk = GaussianNB().fit(X_train, y_train).predict(X_test)
    print("accuracy  ours:", round(np.mean(ours == y_test), 3), " sklearn:", round(np.mean(sk == y_test), 3))
    print("same predictions:", np.array_equal(ours, sk))
