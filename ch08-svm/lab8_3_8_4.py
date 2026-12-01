# lab8_3_8_4.py - Kernels and a real dataset (Labs 8.3, 8.4)
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_circles
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Lab 8.3 - concentric circles: no straight line can separate them
X, y = make_circles(n_samples=300, factor=0.5, noise=0.2, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
models = {"linear": SVC(kernel="linear"), "rbf, gamma=1": SVC(kernel="rbf", gamma=1),
          "rbf, gamma=10": SVC(kernel="rbf", gamma=10), "rbf, gamma=100": SVC(kernel="rbf", gamma=100)}
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (name, model) in zip(axes, models.items()):
    model.fit(X_train, y_train)
    print(f"Lab 8.3  {name:<15} train {model.score(X_train, y_train):.3f}  test {model.score(X_test, y_test):.3f}")
    DecisionBoundaryDisplay.from_estimator(model, X, alpha=0.3, cmap="coolwarm", ax=ax)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=10)
    ax.set_title(name)
plt.show()
# large gamma = very curvy boundary: perfect on training data, worse on test data (overfitting)

# Lab 8.4 - Iris with three kernels
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
for kernel in ["linear", "poly", "rbf"]:
    model = make_pipeline(StandardScaler(), SVC(kernel=kernel)).fit(X_train, y_train)
    print(f"\nLab 8.4  kernel = {kernel}")
    print(classification_report(y_test, model.predict(X_test), digits=3))
