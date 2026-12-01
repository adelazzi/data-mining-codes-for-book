# preprocessing_steps.py - Chapter 2 code listings, exactly as printed in the book, in order.
# Labs 2.1 (missing values), 2.2 (scaling), 2.3 (z-score outliers), 2.5 (IQR outliers).

# ---- step0_imports.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ---- step1_load.py
data = pd.DataFrame({
    'Age':    [23, 45, 34, np.nan, 29, 67, 88],
    'Income': [30000, np.nan, 50000, 42000, 39000, 120000, 130000],
    'Gender': ['Male', 'Female', np.nan, 'Male', 'Female', 'Female', 'Male'],
})
print("Dataset preview:")
print(data)

# ---- step2_cleaning.py
# Fill missing numerical values (mean for Age, median for Income)
data['Age'] = data['Age'].fillna(data['Age'].mean())
data['Income'] = data['Income'].fillna(data['Income'].median())

# Fill the missing categorical value with the mode
data['Gender'] = data['Gender'].fillna(data['Gender'].mode()[0])

print("\nCleaned dataset:")
print(data)

# ---- step3_normalization.py
scaler = MinMaxScaler()
data[['Age_norm', 'Income_norm']] = scaler.fit_transform(data[['Age', 'Income']])

print("\nAfter normalisation:")
print(data[['Age', 'Age_norm', 'Income', 'Income_norm']])

# ---- step4_standardization.py
zscaler = StandardScaler()
data[['Age_z', 'Income_z']] = zscaler.fit_transform(data[['Age', 'Income']])

print("\nAfter z-score standardisation:")
print(data[['Age', 'Age_z', 'Income', 'Income_z']])

# ---- step5_outliers_zscore.py
# Mark rows whose z-score is above 3 or below -3
outliers = np.abs(data['Income_z']) > 3
print("\nOutlier rows (z-score method):")
print(data[outliers])

# ---- step6_outliers_iqr.py
Q1 = data['Income'].quantile(0.25)
Q3 = data['Income'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

iqr_outliers = data[(data['Income'] < lower_bound) | (data['Income'] > upper_bound)]
print("\nOutliers detected via IQR:")
print(iqr_outliers)

# ---- step7_boxplot.py
sns.boxplot(x=data['Income'])
plt.title("Income distribution and outliers")
plt.show()

