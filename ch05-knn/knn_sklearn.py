# knn_sklearn.py - Listing of Chapter 5 ("Python implementation"), as printed in the book,
# with the few lines of setup that the book leaves out.
#
# Usage:  python ch05-knn/knn_sklearn.py

# --- setup (not printed in the book) -------------------------------------------
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- listing: knn_sklearn.py ---------------------------------------------------
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)          # just stores the data
y_pred = model.predict(X_test)       # the real work happens here
print("Accuracy:", accuracy_score(y_test, y_pred))
