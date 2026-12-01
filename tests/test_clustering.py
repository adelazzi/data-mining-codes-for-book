"""From-scratch clustering of Chapters 11-14 vs. scikit-learn / SciPy."""
import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, is_monotonic, is_valid_linkage, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_iris, make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from conftest import load

X = StandardScaler().fit_transform(load_iris().data)


def test_kmeans():
    km = load("ch11-kmeans/kmeans.py")
    Xb, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=0)
    ours = km.KMeans(k=4).fit(Xb)
    assert np.isclose(ours.inertia_, KMeans(4, n_init=10, random_state=0).fit(Xb).inertia_)
    assert np.array_equal(ours.labels, cdist(Xb, ours.centroids).argmin(axis=1))


def test_pam_cannot_be_improved_by_one_swap():
    pam = load("ch12-kmedoids/pam.py").PAM(k=3).fit(X)
    assert np.array_equal(pam.medoids, X[pam.medoid_indices])          # real data points
    for i in range(3):
        for h in range(len(X)):
            trial = pam.medoid_indices.copy()
            trial[i] = h
            assert cdist(X, X[trial]).min(axis=1).sum() >= pam.cost - 1e-9


def test_clara_close_to_pam():
    clara, pam = load("ch12-kmedoids/clara.py"), load("ch12-kmedoids/pam.py")
    Xb, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.8, random_state=0)
    assert clara.clara(Xb, 4)[1] <= pam.PAM(4).fit(Xb).cost * 1.05


@pytest.mark.parametrize("method", ["single", "complete", "average"])
def test_agnes_matches_scipy(method):
    Z = load("ch13-hierarchical/agnes.py").agnes(X, method)
    ref = linkage(X, method)
    assert np.allclose(np.sort(Z[:, 2]), ref[:, 2])
    for k in [2, 3, 5]:
        assert adjusted_rand_score(fcluster(Z, k, "maxclust"), fcluster(ref, k, "maxclust")) == 1


def test_diana_builds_a_valid_tree():
    Z = load("ch13-hierarchical/diana.py").diana(X)
    assert is_valid_linkage(Z) and is_monotonic(Z)
    setosa = load_iris().target == 0
    assert adjusted_rand_score(setosa, fcluster(Z, 2, "maxclust")) == 1   # setosa split first


def test_dbscan_matches_sklearn():
    Xm, _ = make_moons(n_samples=300, noise=0.06, random_state=0)
    Xm = np.vstack([Xm, [[2.5, 1.5], [-1.5, -1]]])
    ours = load("ch14-dbscan/dbscan.py").dbscan(Xm, eps=0.2, min_samples=5)
    assert np.array_equal(ours, DBSCAN(eps=0.2, min_samples=5).fit_predict(Xm))
