# clara.py - CLARA: PAM on small random samples, for bigger datasets (extra, Chapter 12)
import time

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs

from pam import PAM


def clara(X, k, n_samples=5, sample_size=100, seed=0):
    rng = np.random.default_rng(seed)
    best_cost, best_medoids = np.inf, None
    for _ in range(n_samples):
        sample = X[rng.choice(len(X), sample_size, replace=False)]
        medoids = PAM(k).fit(sample).medoids               # PAM on the sample only
        cost = cdist(X, medoids).min(axis=1).sum()         # but judged on ALL the points
        if cost < best_cost:
            best_cost, best_medoids = cost, medoids
    return best_medoids, best_cost


if __name__ == "__main__":
    X, _ = make_blobs(n_samples=1000, centers=4, cluster_std=0.8, random_state=0)
    start = time.time()
    medoids, cost = clara(X, k=4)
    print(f"CLARA: cost {cost:.1f} in {time.time() - start:.2f} s")
    start = time.time()
    pam = PAM(k=4).fit(X)
    print(f"PAM:   cost {pam.cost:.1f} in {time.time() - start:.2f} s  (almost the same cost, much slower)")
