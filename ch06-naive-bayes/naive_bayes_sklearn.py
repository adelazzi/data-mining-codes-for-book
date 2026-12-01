# naive_bayes_sklearn.py - Labs 6.1 and 6.3: the book's listing, with the data it needs

# --- Lab 6.1 (setup, not printed in the book): 3 newsgroups as word counts
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer

cats = ["rec.sport.hockey", "sci.space", "talk.politics.guns"]
train = fetch_20newsgroups(subset="train", categories=cats, remove=("headers", "footers", "quotes"))
test = fetch_20newsgroups(subset="test", categories=cats, remove=("headers", "footers", "quotes"))
vectorizer = CountVectorizer(stop_words="english")
X_train, y_train = vectorizer.fit_transform(train.data), train.target
X_test, y_test = vectorizer.transform(test.data), test.target

# --- Lab 6.3: listing naive_bayes_sklearn.py, as printed in the book
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

model = MultinomialNB(alpha=1.0)     # alpha=1.0 is Laplace smoothing
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
