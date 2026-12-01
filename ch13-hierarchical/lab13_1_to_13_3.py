# lab13_1_to_13_3.py - Linkages, dendrogram cuts, AGNES vs. DIANA (Labs 13.1, 13.2, 13.3)
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from agnes import agnes
from diana import diana

X = StandardScaler().fit_transform(load_iris().data)

# Lab 13.1 - the four linkages
for method in ["single", "complete", "average", "ward"]:
    labels = AgglomerativeClustering(n_clusters=3, linkage=method).fit_predict(X)
    print(f"{method:<9} cluster sizes {np.bincount(labels)}  silhouette {silhouette_score(X, labels):.3f}")
# single linkage "chains" points together: one huge cluster and tiny ones

# Lab 13.2 - dendrogram, cut at different heights
Z = linkage(X, method="ward")
dendrogram(Z, no_labels=True)
for height in [20, 10, 6]:
    n_clusters = fcluster(Z, t=height, criterion="distance").max()
    plt.axhline(height, linestyle="--", color="red")
    print(f"cut at height {height:>2} -> {n_clusters} clusters")
plt.title("Lab 13.2 - Iris dendrogram (ward) and three cuts")
plt.show()

# Lab 13.3 - AGNES (bottom-up) vs. DIANA (top-down), both from scratch
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, Z) in zip(axes, [("AGNES (average linkage)", agnes(X)), ("DIANA", diana(X))]):
    dendrogram(Z, no_labels=True, ax=ax)
    ax.set_title(name)
    print(name, "- sizes for 3 clusters:", np.bincount(fcluster(Z, 3, criterion="maxclust"))[1:])
plt.show()
