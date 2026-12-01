# kmeans_iris.py - Chapter 11 listing, exactly as printed in the book (Labs 11.1, 11.2)
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Load the dataset (we ignore the labels)
iris = load_iris()
X = iris.data[:, :2]          # first two features, for visualisation

# Apply K-Means
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Plot the clusters and their centroids
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=200, c='red', marker='X', label='Centroids')
plt.xlabel("Sepal length")
plt.ylabel("Sepal width")
plt.title("K-Means clustering (Iris dataset)")
plt.legend()
plt.show()
