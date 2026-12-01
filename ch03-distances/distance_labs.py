# distance_labs.py - Labs 3.1 to 3.5 on the Pima diabetes data (Chapter 3)
# Same data as the book's load_diabetes.py, read from the local copy in datasets/.
from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from distances import cosine_similarity, euclidean, manhattan, minkowski

df = pd.DataFrame(arff.loadarff(Path(__file__).parent.parent / "datasets/small/diabetes.arff")[0])
features = df.drop(columns="class")          # preg, plas, pres, skin, insu, mass, pedi, age

# Lab 3.1 - distances between patient 0 and patient 1
p, q = features.iloc[0], features.iloc[1]
print("Lab 3.1  Euclidean:", round(euclidean(p, q), 2), " Manhattan:", round(manhattan(p, q), 2),
      " Minkowski r=3:", round(minkowski(p, q, 3), 2))

# Lab 3.2 - cosine similarity: close to 1 = similar profiles, whatever the magnitude
print("Lab 3.2  cosine similarity:", round(cosine_similarity(p, q), 4))

# Lab 3.3 - normalisation vs. standardisation
normalised = pd.DataFrame(MinMaxScaler().fit_transform(features), columns=features.columns)
standardised = pd.DataFrame(StandardScaler().fit_transform(features), columns=features.columns)
print("\nLab 3.3  min-max (every value in [0, 1]):\n", normalised.head().round(2))
print("z-scores (mean 0, std 1):\n", standardised.head().round(2))

# Lab 3.4 - outliers: |z| > 3, then the IQR rule on insulin and BMI
print("\nLab 3.4  rows with a |z| > 3:", (standardised.abs() > 3).any(axis=1).sum())
for col in ["insu", "mass"]:
    q1, q3 = features[col].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    print(f"  {col}: bounds [{low:.1f}, {high:.1f}] ->",
          ((features[col] < low) | (features[col] > high)).sum(), "outliers")

# Lab 3.5 - distances after normalisation
pn, qn = normalised.iloc[0], normalised.iloc[1]
print("\nLab 3.5  Euclidean raw:", round(euclidean(p, q), 2), " normalised:", round(euclidean(pn, qn), 2))
print("On raw data glucose (plas) dominates the distance because its values are large;")
print("after normalisation every feature counts on the same scale.")
