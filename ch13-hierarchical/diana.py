# diana.py - DIANA (top-down hierarchical clustering) from scratch (Chapter 13, Lab 13.3)
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster
from scipy.spatial.distance import cdist
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler


def split(D, members):
    """Split one cluster in two: the most isolated point starts a 'splinter group',
    then every point closer (on average) to that group than to the rest joins it."""
    rest = list(members)
    splinter = [rest.pop(int(np.argmax(D[np.ix_(rest, rest)].mean(axis=1))))]
    while len(rest) > 1:
        gain = [D[p, rest].sum() / (len(rest) - 1) - D[p, splinter].mean() for p in rest]
        if max(gain) <= 0:
            break
        splinter.append(rest.pop(int(np.argmax(gain))))
    return splinter, rest


def diana(X):
    n, D = len(X), cdist(X, X)
    clusters, splits = [list(range(n))], []
    while len(clusters) < n:
        big = max([c for c in clusters if len(c) > 1], key=lambda c: D[np.ix_(c, c)].max())  # widest first
        clusters.remove(big)
        a, b = split(D, big)
        clusters += [a, b]
        splits.append((a, b, D[np.ix_(big, big)].max()))
    # SciPy wants merges from the bottom up: read the splits backwards
    ids, Z = {(i,): i for i in range(n)}, []
    for a, b, height in reversed(splits):
        ka, kb = tuple(sorted(a)), tuple(sorted(b))
        Z.append([ids[ka], ids[kb], height, len(a) + len(b)])
        ids[tuple(sorted(a + b))] = n + len(Z) - 1
    return np.array(Z, dtype=float)


if __name__ == "__main__":
    X = StandardScaler().fit_transform(load_iris().data)
    Z = diana(X)
    print("cluster sizes for 3 clusters:", np.bincount(fcluster(Z, 3, criterion="maxclust"))[1:])
    dendrogram(Z, no_labels=True)
    plt.title("DIANA dendrogram (Iris)")
    plt.show()
