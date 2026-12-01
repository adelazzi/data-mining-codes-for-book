# agnes.py - AGNES (bottom-up hierarchical clustering) from scratch (Chapter 13)
# Returns a SciPy "linkage matrix", so SciPy can draw the dendrogram and cut it.
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import cdist   # all pairwise distances (euclidean() of ch03)
from sklearn.datasets import make_blobs


def agnes(X, method="average"):
    n = len(X)
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    ids, sizes = list(range(n)), np.ones(n)     # cluster id and size stored in each row of D
    Z = []
    for step in range(n - 1):
        i, j = sorted(np.unravel_index(np.argmin(D), D.shape))   # 1. the two closest clusters
        Z.append([min(ids[i], ids[j]), max(ids[i], ids[j]), D[i, j], sizes[i] + sizes[j]])
        # 2. distance from the merged cluster (kept in row i) to every other cluster
        if method == "single":
            new = np.minimum(D[i], D[j])                          # closest pair of points
        elif method == "complete":
            new = np.maximum(D[i], D[j])                          # farthest pair of points
        else:                                                     # average of all pairs
            new = (sizes[i] * D[i] + sizes[j] * D[j]) / (sizes[i] + sizes[j])
        D[i, :] = D[:, i] = new
        D[j, :] = D[:, j] = np.inf                                # cluster j no longer exists
        D[i, i] = np.inf
        ids[i], sizes[i] = n + step, sizes[i] + sizes[j]
    return np.array(Z)


if __name__ == "__main__":
    X, _ = make_blobs(n_samples=200, centers=4, cluster_std=1.2, random_state=42)
    for method in ["single", "complete", "average"]:
        same = np.allclose(np.sort(agnes(X, method)[:, 2]), linkage(X, method)[:, 2])
        print(f"{method:<9} same merge heights as scipy: {same}")

    Z = agnes(X, "average")
    labels = fcluster(Z, 4, criterion="maxclust")                # cut the tree into 4 clusters
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    dendrogram(Z, no_labels=True, ax=axes[0])
    axes[0].set_title("AGNES dendrogram (average linkage)")
    axes[1].scatter(X[:, 0], X[:, 1], c=labels)
    axes[1].set_title("cut into 4 clusters")
    plt.show()
