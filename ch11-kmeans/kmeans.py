# kmeans.py - K-Means from scratch (Chapter 11)
import numpy as np
from scipy.spatial.distance import cdist   # all point-centroid distances at once (euclidean() of ch03)
from sklearn import cluster
from sklearn.datasets import make_blobs


class KMeans:
    def __init__(self, k=3, n_init=10, max_iter=100, seed=0):
        self.k, self.n_init, self.max_iter, self.seed = k, n_init, max_iter, seed

    def run_once(self, X, rng):
        centroids = X[rng.choice(len(X), self.k, replace=False)]   # 1. k random points as centroids
        for _ in range(self.max_iter):
            labels = cdist(X, centroids).argmin(axis=1)            # 2. nearest centroid for each point
            new = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
                            for j in range(self.k)])               # 3. centroid = mean of its points
            if np.allclose(new, centroids):                        # 4. stop when nothing moves
                break
            centroids = new
        labels = cdist(X, centroids).argmin(axis=1)
        inertia = np.sum((X - centroids[labels]) ** 2)             # WCSS
        return inertia, centroids, labels

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        # the result depends on the random start: keep the best of n_init runs
        runs = [self.run_once(X, rng) for _ in range(self.n_init)]
        self.inertia_, self.centroids, self.labels = min(runs, key=lambda run: run[0])
        return self


if __name__ == "__main__":
    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=0)
    ours = KMeans(k=4).fit(X)
    sk = cluster.KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    print("inertia (WCSS)  ours:", round(ours.inertia_, 2), " sklearn:", round(sk.inertia_, 2))
    print("centroids:\n", ours.centroids.round(2))
