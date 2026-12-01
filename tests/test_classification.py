"""From-scratch code of Chapters 2-9 vs. scikit-learn / SciPy."""
import numpy as np
import pytest
from scipy.spatial import distance
from sklearn import metrics
from sklearn.datasets import load_iris, make_blobs
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from conftest import load

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


def test_distances():
    d = load("ch03-distances/distances.py")
    p, q = np.random.default_rng(0).normal(size=(2, 5))
    assert np.isclose(d.euclidean(p, q), distance.euclidean(p, q))
    assert np.isclose(d.manhattan(p, q), distance.cityblock(p, q))
    assert np.isclose(d.minkowski(p, q, 3), distance.minkowski(p, q, 3))
    assert np.isclose(d.cosine_similarity(p, q), 1 - distance.cosine(p, q))


def test_metrics():
    m = load("ch04-metrics/metrics.py")
    t, p = np.random.default_rng(0).integers(0, 2, (2, 200))
    expected = (metrics.accuracy_score(t, p), metrics.precision_score(t, p),
                metrics.recall_score(t, p), metrics.f1_score(t, p))
    assert np.allclose(m.scores(t, p), expected)


def test_pca():
    pca = load("ch02-preprocessing/pca.py")
    Xs = StandardScaler().fit_transform(X)
    projected, ratio = pca.pca_from_scratch(Xs, 2)
    sk = PCA(2).fit(Xs)
    assert np.allclose(ratio[:2], sk.explained_variance_ratio_)
    assert np.allclose(np.abs(projected), np.abs(sk.transform(Xs)))


@pytest.mark.parametrize("metric", ["euclidean", "cityblock"])
@pytest.mark.parametrize("weighted", [False, True])
def test_knn(metric, weighted):
    knn = load("ch05-knn/knn.py")
    ours = knn.KNN(5, metric, weighted).fit(X_train, y_train).predict(X_test)
    sk = KNeighborsClassifier(5, metric=metric, weights="distance" if weighted else "uniform")
    assert np.mean(ours == sk.fit(X_train, y_train).predict(X_test)) >= 0.97


def test_gaussian_nb_and_constant_feature():
    nb = load("ch06-naive-bayes/gaussian_nb.py")
    Xc_train = np.column_stack([X_train, np.ones(len(X_train))])   # variance 0: no division by 0
    Xc_test = np.column_stack([X_test, np.ones(len(X_test))])
    with np.errstate(all="raise"):
        ours = nb.GaussianNaiveBayes().fit(Xc_train, y_train).predict(Xc_test)
    assert np.array_equal(ours, GaussianNB().fit(Xc_train, y_train).predict(Xc_test))


def test_multinomial_nb():
    nb = load("ch06-naive-bayes/multinomial_nb.py")
    docs = ["goal match team win", "team coach match", "vote law parliament",
            "president vote election", "goal penalty team", "law election minister"]
    labels = np.array([0, 0, 1, 1, 0, 1])
    Xd = CountVectorizer().fit_transform(docs)
    ours = nb.MultinomialNaiveBayes().fit(Xd, labels)
    assert np.array_equal(ours.predict(Xd), MultinomialNB().fit(Xd, labels).predict(Xd))
    batches = nb.MultinomialNaiveBayes().partial_fit(Xd[:3], labels[:3], [0, 1])
    batches.partial_fit(Xd[3:], labels[3:], [0, 1])
    assert np.allclose(batches.counts, ours.counts)          # same as learning all at once


def test_decision_tree():
    dt = load("ch07-decision-trees/decision_tree.py")
    assert np.isclose(dt.entropy(np.array([0, 0, 1, 1])), 1.0)
    assert np.isclose(dt.gini(np.array([0, 0, 1, 1])), 0.5)
    for criterion in ["entropy", "gini"]:
        ours = dt.DecisionTree(3, criterion).fit(X_train, y_train)
        sk = DecisionTreeClassifier(max_depth=3, criterion=criterion, random_state=0).fit(X_train, y_train)
        assert np.mean(ours.predict(X_test) == y_test) >= sk.score(X_test, y_test) - 0.05


def test_linear_svm():
    svm = load("ch08-svm/svm_scratch.py")
    Xb, yb = make_blobs(n_samples=120, centers=2, cluster_std=1.5, random_state=6)
    Xb, yb = StandardScaler().fit_transform(Xb), np.where(yb == 0, -1, 1)
    ours = svm.LinearSVM(C=1.0).fit(Xb, yb)
    assert np.allclose(ours.w, SVC(kernel="linear", C=1.0).fit(Xb, yb).coef_[0], atol=0.05)


def test_mlp_learns_xor():
    mlp = load("ch09-neural-networks/mlp_scratch.py")
    Xx, yx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), np.array([0, 1, 1, 0])
    assert np.array_equal(mlp.MLP().fit(Xx, yx).predict(Xx), yx)
