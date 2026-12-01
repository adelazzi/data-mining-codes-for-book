# scaling.py - Lab 2.2: normalisation and standardisation (Chapter 2)
import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

X = np.array([[50000, 25], [80000, 40], [120000, 36], [65000, 52]], dtype=float)  # income, age

# Min-max normalisation: (x - min) / (max - min)  -> every column in [0, 1]
by_hand = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
print("Min-max by hand:\n", by_hand.round(3))
print("MinMaxScaler gives the same:", np.allclose(by_hand, MinMaxScaler().fit_transform(X)))

# Z-score standardisation: (x - mean) / std  -> mean 0, standard deviation 1
by_hand = (X - X.mean(axis=0)) / X.std(axis=0)
print("\nZ-score by hand:\n", by_hand.round(3))
print("StandardScaler gives the same:", np.allclose(by_hand, StandardScaler().fit_transform(X)))

# Robust scaling: (x - median) / IQR  -> less sensitive to outliers
print("\nRobustScaler:\n", RobustScaler().fit_transform(X).round(3))
