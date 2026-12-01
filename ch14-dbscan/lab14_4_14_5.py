# lab14_4_14_5.py - Outliers and GPS hot spots (Labs 14.4, 14.5)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

rng = np.random.default_rng(0)

# Lab 14.4 - add 8 far-away points: DBSCAN labels them as noise (-1)
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
outliers = np.array([[-6, 0], [-5, 9], [0, -3], [3, 10], [6, -1], [7, 7], [-3, 6], [4, 3]])
labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(np.vstack([X, outliers]))
print("Lab 14.4  labels of the 8 outliers:", labels[-8:])

# Lab 14.5 - taxi pick-ups (synthetic GPS points around 3 busy places in Algiers)
hot_spots = {"Grande Poste": (36.773, 3.059), "Bab Ezzouar": (36.721, 3.183), "Airport": (36.691, 3.215)}
gps = np.vstack([rng.normal(centre, 0.003, (150, 2)) for centre in hot_spots.values()]
                + [np.column_stack([rng.uniform(36.68, 36.80, 120), rng.uniform(3.0, 3.25, 120)])])

# latitude/longitude: use the haversine distance on radians; eps = 0.4 km / Earth radius
labels = DBSCAN(eps=0.4 / 6371, min_samples=20, metric="haversine").fit_predict(np.radians(gps))
print(f"Lab 14.5  {labels.max() + 1} hot spots, {np.sum(labels == -1)} isolated pick-ups")
for c in range(labels.max() + 1):
    print(f"  hot spot {c}: {np.sum(labels == c)} pick-ups around {gps[labels == c].mean(axis=0).round(3)}")

plt.scatter(gps[:, 1], gps[:, 0], c=labels, s=8)
plt.xlabel("longitude")
plt.ylabel("latitude")
plt.title("Lab 14.5 - taxi pick-up hot spots")
plt.show()
