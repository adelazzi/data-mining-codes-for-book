# lab7_1_to_7_3.py - First tree, splitting criteria, pruning (Labs 7.1, 7.2, 7.3)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Lab 7.1 - a small "play tennis" dataset
data = pd.DataFrame({
    "Weather": ["Sunny", "Sunny", "Overcast", "Rain", "Rain", "Rain", "Overcast",
                "Sunny", "Sunny", "Rain", "Sunny", "Overcast", "Overcast", "Rain"],
    "Temperature": ["Hot", "Hot", "Hot", "Mild", "Cool", "Cool", "Cool",
                    "Mild", "Cool", "Mild", "Mild", "Mild", "Hot", "Mild"],
    "Humidity": ["High", "High", "High", "High", "Normal", "Normal", "Normal",
                 "High", "Normal", "Normal", "Normal", "High", "Normal", "High"],
    "Play": ["No", "No", "Yes", "Yes", "Yes", "No", "Yes", "No", "Yes", "Yes", "Yes", "Yes", "Yes", "No"],
})
print(data.shape, "\n", data["Play"].value_counts())
X = pd.get_dummies(data.drop(columns="Play"), dtype=int)       # encode the categories
tree = DecisionTreeClassifier(criterion="entropy").fit(X, data["Play"])
plot_tree(tree, feature_names=list(X.columns), class_names=list(tree.classes_), filled=True)
plt.title("Lab 7.1 - Play tennis?")
plt.show()

# Lab 7.2 - entropy vs. gini (breast cancer data)
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
for criterion in ["entropy", "gini"]:
    t = DecisionTreeClassifier(criterion=criterion, random_state=0).fit(X_train, y_train)
    print(f"Lab 7.2  {criterion}: depth {t.get_depth()}, train {t.score(X_train, y_train):.3f}, "
          f"test {t.score(X_test, y_test):.3f}")

# Lab 7.3 - a full tree overfits (train 100%), a pruned tree generalises
full = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
pruned = DecisionTreeClassifier(max_depth=3, min_samples_split=5, random_state=0).fit(X_train, y_train)
for name, t in [("full", full), ("pruned", pruned)]:
    print(f"\nLab 7.3  {name} tree, train accuracy {t.score(X_train, y_train):.3f}")
    print(classification_report(y_test, t.predict(X_test), digits=3))
plot_tree(pruned, filled=True)
plt.title("Lab 7.3 - pruned tree (max_depth=3)")
plt.show()
