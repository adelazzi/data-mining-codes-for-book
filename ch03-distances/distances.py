# distances.py - Distance measures from scratch (Chapter 3)
# These small functions are reused later: KNN (ch05), K-Means (ch11), K-Medoids (ch12)...
import numpy as np
from scipy.spatial import distance


def euclidean(p, q):
    return np.sqrt(np.sum((np.asarray(p) - np.asarray(q)) ** 2))


def manhattan(p, q):
    return np.sum(np.abs(np.asarray(p) - np.asarray(q)))


def minkowski(p, q, r=3):          # r = 1: Manhattan, r = 2: Euclidean
    return np.sum(np.abs(np.asarray(p) - np.asarray(q)) ** r) ** (1 / r)


def cosine_similarity(p, q):       # 1 = same direction, 0 = unrelated
    return np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q))


if __name__ == "__main__":
    p, q = [1, 2, 3], [4, 0, 8]
    print("Euclidean:", euclidean(p, q), " scipy:", distance.euclidean(p, q))
    print("Manhattan:", manhattan(p, q), " scipy:", distance.cityblock(p, q))
    print("Minkowski r=3:", minkowski(p, q), " scipy:", distance.minkowski(p, q, 3))
    print("Cosine similarity:", cosine_similarity(p, q), " scipy:", 1 - distance.cosine(p, q))

    # Same direction, 10x longer: far away, but the cosine similarity is 1
    print("\n[1,2,3] vs [10,20,30]: Euclidean =", round(euclidean(p, [10, 20, 30]), 2),
          " cosine =", round(cosine_similarity(p, [10, 20, 30]), 2))
