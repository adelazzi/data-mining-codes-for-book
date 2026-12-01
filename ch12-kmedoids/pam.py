# pam.py - K-Medoids with the PAM algorithm, from scratch (Chapter 12)
import numpy as np
from scipy.spatial.distance import cdist   # all pairwise distances at once (euclidean() of ch03)
from sklearn.datasets import make_blobs


class PAM:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X):
        D = cdist(X, X)                                    # distance between every pair of points

        def cost(medoids):                                 # each point -> its nearest medoid
            return D[:, medoids].min(axis=1).sum()

        # BUILD: start with the most central point, then add the point that lowers the cost most
        medoids = [int(D.sum(axis=1).argmin())]
        while len(medoids) < self.k:
            medoids.append(int(np.argmin([cost(medoids + [h]) for h in range(len(X))])))

        # SWAP: replace a medoid by another point while it lowers the total cost
        improved = True
        while improved:
            improved = False
            for i in range(self.k):
                for h in range(len(X)):
                    trial = medoids[:i] + [h] + medoids[i + 1:]
                    if cost(trial) < cost(medoids) - 1e-9:
                        medoids, improved = trial, True

        self.medoid_indices = np.array(medoids)
        self.medoids = X[medoids]                          # medoids are real data points
        self.labels = D[:, medoids].argmin(axis=1)
        self.cost = cost(medoids)
        return self


if __name__ == "__main__":
    X, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.8, random_state=0)
    X = np.vstack([X, [[10, 10], [-10, -10]]])             # two outliers
    pam = PAM(k=3).fit(X)
    print("medoids (real points):\n", pam.medoids.round(2))
    print("cluster sizes:", np.bincount(pam.labels), " total cost:", round(pam.cost, 2))
