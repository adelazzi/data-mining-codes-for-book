# lab12_1_to_12_4.py - K-Medoids labs (Chapter 12)
# The book suggests scikit-learn-extra's KMedoids; it no longer installs with recent NumPy,
# so we use our pam.py (same algorithm).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from pam import PAM

# Lab 12.1 - Iris without labels, standardised
X = StandardScaler().fit_transform(load_iris().data)

# Lab 12.2 - K-Medoids with K = 3, drawn in 2-D with PCA
pam = PAM(k=3).fit(X)
pca = PCA(n_components=2).fit(X)
X2, medoids2 = pca.transform(X), pca.transform(pam.medoids)
plt.scatter(X2[:, 0], X2[:, 1], c=pam.labels, s=15)
plt.scatter(medoids2[:, 0], medoids2[:, 1], c="red", marker="X", s=200, label="medoids")
plt.legend()
plt.title("Lab 12.2 - K-Medoids on Iris (PCA view)")
plt.show()

# Lab 12.3 - comparison with K-Means
kmeans = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
print("silhouette  K-Medoids:", round(silhouette_score(X, pam.labels), 3),
      " K-Means:", round(silhouette_score(X, kmeans.labels_), 3))

# Lab 12.4 - real data with outliers: credit-card clients
cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]
clients = pd.read_csv(Path(__file__).parent.parent / "datasets/medium/UCI_Credit_Card.csv")[cols]
clients = clients.sample(600, random_state=0)
Xc = StandardScaler().fit_transform(clients)
print("\nclients with a value more than 3 std from the mean:", (np.abs(Xc) > 3).any(axis=1).sum())

pam = PAM(k=3).fit(Xc)
kmeans = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Xc)
print("cluster sizes  K-Medoids:", np.bincount(pam.labels), " K-Means:", np.bincount(kmeans.labels_))
print("\nK-Medoids centres = real, typical clients:\n", clients.iloc[pam.medoid_indices])
centres = StandardScaler().fit(clients).inverse_transform(kmeans.cluster_centers_)
print("\nK-Means centres = averages, pulled by the extreme clients:\n",
      pd.DataFrame(centres, columns=cols).round(0))
