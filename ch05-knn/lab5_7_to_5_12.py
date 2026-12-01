# lab5_7_to_5_12.py - KNN labs 5.7 to 5.12 (Chapter 5)
import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from knn import KNN

X, y = make_classification(n_samples=150, n_features=2, n_classes=3, n_clusters_per_class=1,
                           n_redundant=0, random_state=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
rng = np.random.default_rng(0)


def accuracy(model, X_tr=X_train, y_tr=y_train, X_te=X_test):
    return accuracy_score(y_test, model.fit(X_tr, y_tr).predict(X_te))


# Labs 5.7 and 5.8 - our KNN vs. scikit-learn
for name, model in [("ours", KNN(k=5)), ("sklearn", KNeighborsClassifier(n_neighbors=5))]:
    start = time.time()
    y_pred = model.fit(X_train, y_train).predict(X_test)
    print(f"{name:<8} accuracy {accuracy_score(y_test, y_pred):.3f}  "
          f"time {1000 * (time.time() - start):.1f} ms")
    print(confusion_matrix(y_test, y_pred))
print("weights='distance':", round(accuracy(KNeighborsClassifier(5, weights="distance")), 3))

# Lab 5.9 - noise: flip 10% of the labels, then add 3 random columns
y_noisy = y_train.copy()
flip = rng.choice(len(y_noisy), len(y_noisy) // 10, replace=False)
y_noisy[flip] = (y_noisy[flip] + 1) % 3
noise_train = np.hstack([X_train, rng.normal(0, 3, (len(X_train), 3))])
noise_test = np.hstack([X_test, rng.normal(0, 3, (len(X_test), 3))])
print("\nLab 5.9  clean:", round(accuracy(KNN(5)), 3),
      " flipped labels:", round(accuracy(KNN(5), y_tr=y_noisy), 3),
      " +3 noise columns:", round(accuracy(KNN(5), noise_train, X_te=noise_test), 3))

# Lab 5.10 - curse of dimensionality: (farthest - nearest) / nearest shrinks
for d in [2, 10, 100, 1000]:
    dist = np.linalg.norm(rng.random((500, d)) - rng.random(d), axis=1)
    print(f"Lab 5.10  {d:>4} dimensions: {(dist.max() - dist.min()) / dist.min():.3f}")

# Lab 5.11 - imbalanced classes (90% / 10%): look at the F1-score, not only accuracy
Xi, yi = make_classification(n_samples=1000, n_features=2, n_redundant=0, weights=[0.9],
                             class_sep=0.5, random_state=3)
Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(Xi, yi, test_size=0.3, random_state=0)
yi_pred = KNN(5).fit(Xi_tr, yi_tr).predict(Xi_te)
print(f"\nLab 5.11  accuracy {accuracy_score(yi_te, yi_pred):.3f}, "
      f"F1 of the small class {f1_score(yi_te, yi_pred):.3f}")

# Lab 5.12 - weighted vote: weight = 1 / (distance + eps)
print("Lab 5.12  uniform:", round(accuracy(KNN(9)), 3),
      " weighted:", round(accuracy(KNN(9, weighted=True)), 3))
