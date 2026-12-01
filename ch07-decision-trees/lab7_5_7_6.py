# lab7_5_7_6.py - Real dataset and hyperparameter tuning (Labs 7.5, 7.6)
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=42)

# Lab 7.5 - decision tree vs. logistic regression, and the most important features
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
logreg = LogisticRegression(max_iter=500).fit(X_train, y_train)
print("tree accuracy:", round(tree.score(X_test, y_test), 3),
      " logistic regression:", round(logreg.score(X_test, y_test), 3))
for name, importance in zip(iris.feature_names, tree.feature_importances_):
    print(f"  {name:<18} importance {importance:.2f}")

# Lab 7.6 - GridSearchCV tries every combination with 5-fold cross-validation
grid = GridSearchCV(DecisionTreeClassifier(random_state=0),
                    {"max_depth": [1, 2, 3, 5, None],
                     "min_samples_leaf": [1, 5, 10],
                     "criterion": ["gini", "entropy"]}, cv=5)
grid.fit(X_train, y_train)
print("\nbest parameters:", grid.best_params_)
print("cross-validation accuracy:", round(grid.best_score_, 3), " test accuracy:", round(grid.score(X_test, y_test), 3))
# Bias-variance: max_depth=1 is too simple (underfits), max_depth=None memorises (overfits)
