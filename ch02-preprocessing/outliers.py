# outliers.py - Labs 2.3 and 2.5: outliers with z-scores and with the IQR (Chapter 2)
import matplotlib.pyplot as plt
import numpy as np

values = np.array([12, 14, 13, 15, 14, 13, 12, 15, 14, 13,
                   14, 12, 13, 15, 14, 13, 14, 12, 15, 14, 95])

# Lab 2.3 - z-score: how many standard deviations a value is from the mean
z = (values - values.mean()) / values.std()
print(f"mean = {values.mean():.2f}, std = {values.std():.2f}")
print("values with |z| > 3:", values[np.abs(z) > 3])

# Lab 2.5 - IQR: values far outside the middle 50% of the data
q1, q3 = np.percentile(values, [25, 75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"Q1 = {q1}, Q3 = {q3}, IQR = {iqr}, bounds = [{lower}, {upper}]")
print("values outside the bounds:", values[(values < lower) | (values > upper)])

# A box plot shows the same thing: the points beyond the whiskers are the outliers
plt.boxplot(values)
plt.title("Box plot: the point at the top is an outlier")
plt.show()
