# pca.py - Data reduction with PCA (Chapter 2; also used in Lab 12.2)
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_from_scratch(X, n_components):
    X = X - X.mean(axis=0)                          # 1. centre the data
    values, vectors = np.linalg.eigh(np.cov(X.T))  # 2. eigenvectors of the covariance
    order = np.argsort(values)[::-1]                # 3. largest variance first
    components = vectors[:, order[:n_components]]
    return X @ components, values[order] / values.sum()


if __name__ == "__main__":
    path = Path(__file__).parent.parent / "datasets/small/diabetes.arff"
    data = pd.DataFrame(arff.loadarff(path)[0])
    X = StandardScaler().fit_transform(data.drop(columns="class"))   # PCA needs scaled data
    y = data["class"] == b"tested_positive"

    X2, ratio = pca_from_scratch(X, 2)
    pca = PCA(n_components=2).fit(X)
    print("explained variance - ours:", ratio[:2].round(4),
          " sklearn:", pca.explained_variance_ratio_.round(4))
    print("same projection (up to sign):", np.allclose(np.abs(X2), np.abs(pca.transform(X))))

    plt.scatter(X2[:, 0], X2[:, 1], c=y, cmap="coolwarm", s=10)
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("8 diabetes features reduced to 2 (red = diabetic)")
    plt.show()
