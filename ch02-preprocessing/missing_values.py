# missing_values.py - Lab 2.1: filling missing values (Chapter 2)
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

df = pd.DataFrame({
    "Age":    [23, 45, np.nan, 34, 29, np.nan],
    "Income": [30000, np.nan, 50000, 42000, np.nan, 39000],
    "City":   ["Oran", "Algiers", np.nan, "Oran", "Algiers", "Oran"],
})
print("Missing values per column:\n", df.isna().sum(), "\n")

# 1. By hand with pandas: mean, median, mode
filled = df.copy()
filled["Age"] = filled["Age"].fillna(filled["Age"].mean())
filled["Income"] = filled["Income"].fillna(filled["Income"].median())
filled["City"] = filled["City"].fillna(filled["City"].mode()[0])
print("pandas fillna (mean / median / mode):\n", filled, "\n")

# 2. The same with scikit-learn (useful inside a pipeline)
numeric = ["Age", "Income"]
print("SimpleImputer(strategy='median'):\n",
      SimpleImputer(strategy="median").fit_transform(df[numeric]), "\n")

# 3. KNN imputation: use the values of the 2 most similar rows
print("KNNImputer(n_neighbors=2):\n", KNNImputer(n_neighbors=2).fit_transform(df[numeric]))

# 4. Or simply drop the incomplete rows
print("\nRows left after dropna():", len(df.dropna()), "of", len(df))
