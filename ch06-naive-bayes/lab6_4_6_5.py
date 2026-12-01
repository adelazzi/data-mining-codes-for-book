# lab6_4_6_5.py - Naive Bayes variants, noise and incremental learning (Labs 6.4, 6.5)
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB

cats = ["rec.sport.hockey", "sci.space", "talk.politics.guns"]
train = fetch_20newsgroups(subset="train", categories=cats, remove=("headers", "footers", "quotes"))
test = fetch_20newsgroups(subset="test", categories=cats, remove=("headers", "footers", "quotes"))
vectorizer = CountVectorizer(stop_words="english")
X_train, X_test = vectorizer.fit_transform(train.data), vectorizer.transform(test.data)

# Lab 6.4 - Multinomial (word counts) vs. Bernoulli (word present or not)
for name, model, Xtr, Xte in [("Multinomial", MultinomialNB(), X_train, X_test),
                              ("Bernoulli", BernoulliNB(), X_train > 0, X_test > 0)]:
    pred = model.fit(Xtr, train.target).predict(Xte)
    print(f"{name:<12} accuracy {accuracy_score(test.target, pred):.3f}  "
          f"macro-F1 {f1_score(test.target, pred, average='macro'):.3f}")

# Lab 6.4 - Gaussian NB on numeric data (diabetes), with more and more noise
data = pd.DataFrame(arff.loadarff(Path(__file__).parent.parent / "datasets/small/diabetes.arff")[0])
X, y = data.drop(columns="class").to_numpy(), data["class"] == b"tested_positive"
Xd_train, Xd_test, yd_train, yd_test = train_test_split(X, y, test_size=0.3, random_state=42)
rng = np.random.default_rng(0)
for noise in [0, 0.5, 1, 2]:          # noise in units of each feature's standard deviation
    noisy = Xd_train + rng.normal(0, noise * Xd_train.std(axis=0), Xd_train.shape)
    pred = GaussianNB().fit(noisy, yd_train).predict(Xd_test)
    print(f"Gaussian, noise {noise}: accuracy {accuracy_score(yd_test, pred):.3f}, F1 {f1_score(yd_test, pred):.3f}")

# Lab 6.5 - incremental learning: the documents arrive in batches of 300
model = MultinomialNB()
for start in range(0, X_train.shape[0], 300):
    model.partial_fit(X_train[start:start + 300], train.target[start:start + 300], classes=[0, 1, 2])
    print(f"after {min(start + 300, X_train.shape[0]):>4} documents: "
          f"accuracy {model.score(X_test, test.target):.3f}")
