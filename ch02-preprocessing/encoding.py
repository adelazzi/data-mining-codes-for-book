# encoding.py - Lab 2.4: turning categories into numbers (Chapter 2)
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

df = pd.DataFrame({
    "City": ["Algiers", "Oran", "Constantine", "Oran", "Annaba"],
    "Size": ["small", "large", "medium", "small", "large"],
})

# One-hot encoding: one 0/1 column per city (no false order between cities)
print(pd.get_dummies(df, columns=["City"], dtype=int), "\n")

# Ordinal encoding: for categories that DO have an order (small < medium < large)
encoder = OrdinalEncoder(categories=[["small", "medium", "large"]])
df["Size_code"] = encoder.fit_transform(df[["Size"]]).astype(int)
print(df)

# Warning: using numbers 0, 1, 2 for cities would tell the model that
# Constantine is "between" Algiers and Oran, which means nothing.
