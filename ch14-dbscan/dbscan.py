# dbscan.py - DBSCAN from scratch (Chapter 14)
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist   # all pairwise distances (euclidean() of ch03)
from sklearn import cluster
from sklearn.datasets import make_moons


def dbscan(X, eps=0.5, min_samples=5):
    neighbours = [np.flatnonzero(row <= eps) for row in cdist(X, X)]   # points within eps
    is_core = np.array([len(nb) >= min_samples for nb in neighbours])  # dense enough?
    labels = np.full(len(X), -1)                                       # -1 = noise
    cluster_id = 0
    for i in range(len(X)):
        if labels[i] != -1 or not is_core[i]:
            continue
        labels[i] = cluster_id                     # an unvisited core point starts a cluster
        queue = [i]
        while queue:                               # grow the cluster through core points
            j = queue.pop()
            if is_core[j]:
                for nb in neighbours[j]:
                    if labels[nb] == -1:           # noise or unvisited -> joins the cluster
                        labels[nb] = cluster_id
                        queue.append(nb)
        cluster_id += 1
    return labels


if __name__ == "__main__":
    X, _ = make_moons(n_samples=300, noise=0.06, random_state=0)
    X = np.vstack([X, [[2.5, 1.5], [-1.5, -1]]])  # two outliers
    ours = dbscan(X, eps=0.2, min_samples=5)
    sk = cluster.DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    print("clusters:", ours.max() + 1, " noise points:", np.sum(ours == -1))
    print("same result as sklearn:", np.array_equal(ours, sk))

    plt.scatter(X[:, 0], X[:, 1], c=ours, cmap="viridis", s=15)
    plt.scatter(*X[ours == -1].T, c="red", marker="x", s=60, label="noise")
    plt.legend()
    plt.title("DBSCAN finds the two moons and the outliers")
    plt.show()
