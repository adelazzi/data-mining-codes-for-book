# lab11_1_to_11_4.py - K-Means labs (Chapter 11)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score, silhouette_score

iris = load_iris()
X = iris.data                      # the labels are used only to evaluate, never to train

# Lab 11.1 - look at the data without labels: how many groups do you see?
plt.scatter(X[:, 0], X[:, 1])
plt.xlabel("sepal length")
plt.ylabel("sepal width")
plt.show()

# Lab 11.2 - K = 3, compared with the real species
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
print(pd.crosstab(iris.target_names[iris.target], kmeans.labels_, rownames=["species"], colnames=["cluster"]))

# Lab 11.3 - choosing K: elbow (WCSS) and silhouette
ks = [2, 3, 4, 5]
models = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X) for k in ks]
for k, m in zip(ks, models):
    print(f"K={k}: WCSS {m.inertia_:7.2f}  silhouette {silhouette_score(X, m.labels_):.3f}")
plt.plot(ks, [m.inertia_ for m in models], "o-")
plt.xlabel("K")
plt.ylabel("WCSS (inertia_)")
plt.title("Elbow curve")
plt.show()

# Lab 11.4 - random init vs. k-means++ (one run each, 20 different seeds)
for init in ["random", "k-means++"]:
    wcss = [KMeans(3, init=init, n_init=1, random_state=s).fit(X).inertia_ for s in range(20)]
    print(f"init={init:<10} worst WCSS {max(wcss):.2f}, best {min(wcss):.2f}")

# Lab 11.4 - two extreme outliers pull a centroid away
X_out = np.vstack([X, [[20, 20, 20, 20], [22, 2, 18, 1]]])
print("cluster sizes with outliers:", np.bincount(KMeans(3, n_init=10, random_state=42).fit(X_out).labels_))

# Lab 11.4 - compare with hierarchical clustering
agg = AgglomerativeClustering(n_clusters=3).fit(X)
print("ARI vs. species  K-Means:", round(adjusted_rand_score(iris.target, kmeans.labels_), 3),
      " hierarchical:", round(adjusted_rand_score(iris.target, agg.labels_), 3))
