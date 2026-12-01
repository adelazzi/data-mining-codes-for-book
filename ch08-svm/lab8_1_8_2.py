# lab8_1_8_2.py - Linear SVM and the effect of C (Labs 8.1, 8.2)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_blobs(n_samples=200, centers=2, cluster_std=1.2, random_state=6)
X = StandardScaler().fit_transform(X)          # SVMs are sensitive to the scale of the features
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


def draw(model, ax, title):
    """Decision boundary (solid line), margins (dashed) and support vectors (circled)."""
    DecisionBoundaryDisplay.from_estimator(model, X, response_method="decision_function", ax=ax,
                                           plot_method="contour", levels=[-1, 0, 1], linestyles=["--", "-", "--"])
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm", s=20)
    sv = model.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=100, facecolors="none", edgecolors="k")
    ax.set_title(title)


# Lab 8.1 - linear SVM
model = SVC(kernel="linear").fit(X_train, y_train)
print(f"Lab 8.1  train {model.score(X_train, y_train):.3f}, test {model.score(X_test, y_test):.3f}, "
      f"{len(model.support_vectors_)} support vectors")
draw(model, plt.gca(), "Lab 8.1 - linear SVM")
plt.show()

# Lab 8.2 - mislabel 8 points, then try several values of C
flip = np.random.default_rng(0).choice(len(y_train), 8, replace=False)
y_train[flip] = 1 - y_train[flip]
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, C in zip(axes, [0.1, 1, 10, 100]):
    model = SVC(kernel="linear", C=C).fit(X_train, y_train)
    print(f"Lab 8.2  C={C:<5} margin width {2 / np.linalg.norm(model.coef_):.2f}, "
          f"{len(model.support_vectors_)} support vectors, test {model.score(X_test, y_test):.3f}")
    draw(model, ax, f"C = {C}")
plt.show()
# small C: wide margin, tolerates errors (can underfit); large C: narrow margin (can overfit)
