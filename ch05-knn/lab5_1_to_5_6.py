# lab5_1_to_5_6.py - KNN labs 5.1 to 5.6 (Chapter 5)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from knn import KNN

# Lab 5.1 - generate and display a dataset
X, y = make_classification(n_samples=150, n_features=2, n_classes=3, n_clusters_per_class=1,
                           n_redundant=0, random_state=1)
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k")
plt.title("Lab 5.1 - three classes")
plt.show()

# Lab 5.2 - train-test split (70% / 30%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


# Lab 5.4 - distance functions
def euclidean(p, q):
    return np.sqrt(np.sum((p - q) ** 2))


def manhattan(p, q):
    return np.sum(np.abs(p - q))


print("Lab 5.4  Euclidean:", round(euclidean(X[0], X[1]), 3),
      " Manhattan:", round(manhattan(X[0], X[1]), 3))


# Lab 5.5 - custom KNN predictor for ONE point, step by step
def knn_predict(x, k=5):
    distances = [euclidean(x, xt) for xt in X_train]    # distance to every training point
    nearest = np.argsort(distances)[:k]                 # keep the k nearest
    return np.bincount(y_train[nearest]).argmax()       # majority class


y_pred = np.array([knn_predict(x) for x in X_test])
print("Lab 5.5  accuracy with K=5:", round(np.mean(y_pred == y_test), 3))

# Lab 5.3 - predict a new point
print("Lab 5.3  the point [0.5, 0.5] is class", knn_predict(np.array([0.5, 0.5])))

# Lab 5.6 - choose the best K (the KNN class of knn.py does the same, faster)
ks = range(1, 16)
accuracy = [np.mean(KNN(k).fit(X_train, y_train).predict(X_test) == y_test) for k in ks]
best = max(range(1, 16, 2), key=lambda k: (accuracy[k - 1], k))  # odd K; on a tie, larger K
print("Lab 5.6  best odd K:", best)
plt.plot(ks, accuracy, "o-")
plt.xlabel("K")
plt.ylabel("test accuracy")
plt.title("Lab 5.6 - accuracy vs. K")
plt.show()
