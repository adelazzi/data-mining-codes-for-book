# decision_tree.py - A decision tree from scratch, ID3 style (Chapter 7, Lab 7.4)
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def entropy(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p ** 2)


def information_gain(y, left, impurity=entropy):
    """Impurity before the split minus the weighted impurity of the two children."""
    n, n_left = len(y), left.sum()
    return impurity(y) - (n_left / n * impurity(y[left]) + (n - n_left) / n * impurity(y[~left]))


class DecisionTree:
    def __init__(self, max_depth=3, criterion="entropy"):
        self.max_depth = max_depth
        self.impurity = entropy if criterion == "entropy" else gini

    def fit(self, X, y):
        self.tree = self.build(np.asarray(X), np.asarray(y), depth=0)
        return self

    def build(self, X, y, depth):
        leaf = np.bincount(y).argmax()                  # majority class
        if depth == self.max_depth or len(np.unique(y)) == 1:
            return leaf
        # try every feature and every threshold, keep the split with the largest gain
        splits = [(information_gain(y, X[:, f] <= t, self.impurity), f, t)
                  for f in range(X.shape[1]) for t in np.unique(X[:, f])[:-1]]
        if not splits:
            return leaf
        gain, f, t = max(splits)
        left = X[:, f] <= t
        # a node is (feature, threshold, left subtree, right subtree); a leaf is a class
        return (f, t, self.build(X[left], y[left], depth + 1), self.build(X[~left], y[~left], depth + 1))

    def predict(self, X):
        predictions = []
        for x in np.asarray(X):
            node = self.tree
            while isinstance(node, tuple):              # go down until we reach a leaf
                f, t, left, right = node
                node = left if x[f] <= t else right
            predictions.append(node)
        return np.array(predictions)


if __name__ == "__main__":
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    print("entropy of the training labels:", round(entropy(y_train), 3), " gini:", round(gini(y_train), 3))

    ours = DecisionTree(max_depth=3).fit(X_train, y_train)
    sk = DecisionTreeClassifier(max_depth=3, criterion="entropy").fit(X_train, y_train)
    print(f"root split: feature {ours.tree[0]} <= {ours.tree[1]}")
    print("accuracy  ours:", round(np.mean(ours.predict(X_test) == y_test), 3),
          " sklearn:", round(sk.score(X_test, y_test), 3))
