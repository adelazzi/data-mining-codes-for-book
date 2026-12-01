# multinomial_nb.py - Multinomial Naive Bayes from scratch, for word counts (Lab 6.2)
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha                # alpha = 1 is Laplace smoothing
        self.counts = None

    def partial_fit(self, X, y, classes):
        """Add a batch of documents to the word counts (Lab 6.5: incremental learning)."""
        if self.counts is None:
            self.classes = np.asarray(classes)
            self.docs = np.zeros(len(classes))                  # documents per class
            self.counts = np.zeros((len(classes), X.shape[1]))  # word counts per class
        for i, c in enumerate(self.classes):
            self.docs[i] += np.sum(y == c)
            self.counts[i] += np.asarray(X[y == c].sum(axis=0)).ravel()
        return self

    def fit(self, X, y):
        self.counts = None
        return self.partial_fit(X, y, np.unique(y))

    def predict(self, X):
        log_prior = np.log(self.docs / self.docs.sum())
        smoothed = self.counts + self.alpha                     # P(word | class) with Laplace
        log_word = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self.classes[np.argmax(X @ log_word.T + log_prior, axis=1)]   # add logs, no underflow


if __name__ == "__main__":
    cats = ["rec.sport.hockey", "sci.space", "talk.politics.guns"]
    train = fetch_20newsgroups(subset="train", categories=cats, remove=("headers", "footers", "quotes"))
    test = fetch_20newsgroups(subset="test", categories=cats, remove=("headers", "footers", "quotes"))
    vectorizer = CountVectorizer(stop_words="english")
    X_train, X_test = vectorizer.fit_transform(train.data), vectorizer.transform(test.data)

    ours = MultinomialNaiveBayes().fit(X_train, train.target).predict(X_test)
    sk = MultinomialNB().fit(X_train, train.target).predict(X_test)
    print("accuracy  ours:", round(np.mean(ours == test.target), 4),
          " sklearn:", round(np.mean(sk == test.target), 4))
