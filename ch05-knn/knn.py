# knn.py - K-Nearest Neighbours from scratch (Chapter 5, Labs 5.5 and 5.12)
import numpy as np
from scipy.spatial.distance import cdist   # all the distances at once (euclidean() of ch03)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


class KNN:
    def __init__(self, k=3, metric="euclidean", weighted=False):
        self.k, self.metric, self.weighted = k, metric, weighted   # metric: "euclidean" or "cityblock"

    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y)    # KNN only memorises the data
        return self

    def predict(self, X):
        d = cdist(X, self.X, metric=self.metric)           # 1. distances to every training point
        nearest = np.argsort(d, axis=1)[:, :self.k]        # 2. the k closest
        predictions = []
        for i, idx in enumerate(nearest):
            weights = 1 / (d[i, idx] + 1e-9) if self.weighted else None   # Lab 5.12
            predictions.append(np.bincount(self.y[idx], weights).argmax())  # 3. (weighted) vote
        return np.array(predictions)


if __name__ == "__main__":
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    ours = KNN(k=5).fit(X_train, y_train).predict(X_test)
    sk = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train).predict(X_test)
    print("accuracy  ours:", np.mean(ours == y_test), " sklearn:", np.mean(sk == y_test))
    print("same predictions:", np.array_equal(ours, sk))
