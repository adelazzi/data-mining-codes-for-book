# lab13_4_13_5.py - Evaluation and clustering text documents (Labs 13.4, 13.5)
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Lab 13.4 - silhouette at different cut levels, vs. K-Means
X = StandardScaler().fit_transform(load_iris().data)
Z = linkage(X, method="ward")
for k in range(2, 7):
    hierarchical = fcluster(Z, k, criterion="maxclust")
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    print(f"k={k}: silhouette hierarchical {silhouette_score(X, hierarchical):.3f}, "
          f"K-Means {silhouette_score(X, kmeans):.3f}")
# (for K-Medoids, see ch12-kmedoids/pam.py)

# Lab 13.5 - short news texts: TF-IDF + cosine distance + average linkage
documents = [
    "parliament voted the new election law after a long government debate",
    "the president and the government discussed the election in parliament",
    "opposition parties criticised the government election reform",
    "voters will elect a new president in the national election",
    "the striker scored twice and the team won the football match",
    "the coach praised the team after the football championship match",
    "the goalkeeper saved a penalty in the last minute of the match",
    "fans celebrated the championship as the team won the final match",
    "the new smartphone software has a faster processor and better security",
    "the software update fixes a security bug in the computer operating system",
    "the company released a computer with a new processor and software",
    "a security flaw in the browser software was fixed by the computer update",
]
topics = ["politics"] * 4 + ["sport"] * 4 + ["tech"] * 4
tfidf = TfidfVectorizer(stop_words="english").fit_transform(documents).toarray()
Z = linkage(tfidf, method="average", metric="cosine")
print("\ncluster of each document:", fcluster(Z, 3, criterion="maxclust"))
dendrogram(Z, labels=topics, orientation="right")
plt.title("Lab 13.5 - news dendrogram (cosine distance)")
plt.show()
