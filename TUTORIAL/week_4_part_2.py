import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Section A
# Syntax: df.corr(numeric_only=True)
# numeric_only=True skips text/category columns so correlation does not error.
# Q2: Strongest pair = X1 & X2 (0.92). Negative (-0.91) is still strong.
# Do not keep both X1 and X2 together due to multicollinearity.

# Section B
salary = pd.DataFrame({
    "Salary": [28000, 30000, 32000, 29000, 31000, 30500, 29500]
})
print(salary["Salary"].mean(), salary["Salary"].median(),
      salary["Salary"].std(), salary["Salary"].skew())

salary.loc[len(salary)] = 250000
print(salary["Salary"].mean(), salary["Salary"].median(),
      salary["Salary"].std(), salary["Salary"].skew())

# Changed most: std, mean, and skewness. Most robust: median.
# Skewness is sensitive because extreme values are cubed in its formula.

# Section C
np.random.seed(42)
scores = np.random.normal(65, 8, 1000)
plt.hist(scores, bins=30)
plt.show()

print((scores > 80).mean() * 100)
print((scores < 50).mean() * 100)

# Changing sigma to 15 spreads scores wider with more extremes.
# Changing mean to 75 shifts the whole curve to the right.

# Section D
# - Central tendency: Use median over mean when extreme values exist.
# - Dispersion: Std dev shows consistency that averages alone hide.
# - Skewness: Positive skew means high values pull the right tail.
# - Correlation: Magnitude shows strength; high predictor pairs risk multicollinearity.
# - Normal distribution: Mean sets the centre and std dev sets the width.
# - Outlier: Always investigate outliers before deleting them.
