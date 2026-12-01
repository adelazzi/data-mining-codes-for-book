# lab14_1_to_14_3.py - Synthetic data, Iris, choosing eps (Labs 14.1, 14.2, 14.3)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris, make_blobs, make_circles, make_moons
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Lab 14.1 - three shapes, two settings of (eps, min_samples)
shapes = {"blobs": make_blobs(300, centers=3, cluster_std=0.6, random_state=0)[0],
          "moons": make_moons(300, noise=0.06, random_state=0)[0],
          "circles": make_circles(300, factor=0.45, noise=0.05, random_state=0)[0]}
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for col, (name, X) in enumerate(shapes.items()):
    X = StandardScaler().fit_transform(X)
    for row, (eps, min_samples) in enumerate([(0.1, 5), (0.3, 10)]):
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        axes[row, col].scatter(X[:, 0], X[:, 1], c=labels, s=8)     # noise (-1) is dark purple
        axes[row, col].set_title(f"{name}, eps={eps}: {labels.max() + 1} clusters, "
                                 f"{np.sum(labels == -1)} noise", fontsize=9)
plt.show()

# Lab 14.3 - k-distance graph: sort every point's distance to its 5th neighbour
X = StandardScaler().fit_transform(load_iris().data)
distances, _ = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)
plt.plot(np.sort(distances[:, -1]))
plt.ylabel("distance to the 5th nearest neighbour")
plt.title("Lab 14.3 - k-distance graph: eps = where the curve bends")
plt.show()
for eps in [0.4, 0.6, 0.8, 1.2]:
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"eps={eps}: {labels.max() + 1} clusters, {np.sum(labels == -1)} noise points")

# Lab 14.2 - Iris: DBSCAN vs. K-Means vs. hierarchical
dbscan = DBSCAN(eps=0.8, min_samples=5).fit_predict(X)
kept = dbscan != -1                                    # the silhouette ignores the noise points
print("\nsilhouette  DBSCAN:", round(silhouette_score(X[kept], dbscan[kept]), 3),
      " K-Means:", round(silhouette_score(X, KMeans(3, n_init=10, random_state=0).fit_predict(X)), 3),
      " hierarchical:", round(silhouette_score(X, AgglomerativeClustering(3).fit_predict(X)), 3))
