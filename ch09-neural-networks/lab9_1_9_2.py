# lab9_1_9_2.py - MLP vs. logistic regression, and hyperparameters (Labs 9.1, 9.2)
import warnings

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_moons
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")      # some small networks stop before "converging", on purpose

# Lab 9.1 - a non-linear problem (two moons); the XOR version is in mlp_scratch.py
X, y = make_moons(n_samples=300, noise=0.15, random_state=0)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, model in zip(axes, [MLPClassifier((20,), max_iter=3000, random_state=0), LogisticRegression()]):
    model.fit(X, y)
    DecisionBoundaryDisplay.from_estimator(model, X, alpha=0.3, cmap="coolwarm", ax=ax)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=10)
    ax.set_title(f"{type(model).__name__}: accuracy {model.score(X, y):.2f}")
plt.show()

# Lab 9.2 - Iris: number of hidden neurons x activation function
X, y = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
for neurons in [5, 10, 50]:
    for activation in ["logistic", "tanh", "relu"]:
        model = MLPClassifier((neurons,), activation=activation, max_iter=2000, random_state=0)
        print(f"{neurons:>2} neurons, {activation:<8}: test accuracy {model.fit(X_train, y_train).score(X_test, y_test):.3f}")

# Lab 9.2 - learning rate: too small = slow, larger = faster convergence
for lr in [0.0001, 0.001, 0.01, 0.1]:
    model = MLPClassifier((10,), solver="sgd", learning_rate_init=lr, max_iter=300, random_state=0)
    model.fit(X_train, y_train)
    plt.plot(model.loss_curve_, label=f"learning rate {lr}")
plt.xlabel("epoch")
plt.ylabel("training loss")
plt.legend()
plt.show()
