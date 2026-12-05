import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Mean, Median, Mode, Std, Skewness
df = pd.DataFrame({
    "Name": ["Tom", "James", "Ricky", "Vin", "Steve", "Smith",
             "Jack", "Lee", "Chanchal", "Gasper", "Naviya", "Andres"],
    "Age": [25, 26, 25, 23, 30, 25, 23, 34, 40, 30, 25, 46],
    "Rating": [4.23, 3.24, 3.98, 2.56, 3.20, 4.6,
               3.8, 3.78, 2.98, 4.80, 4.10, 3.65]
})

print(df.mean(numeric_only=True))
print(df.median(numeric_only=True))
print(df.mode())
print(df.std(numeric_only=True))
print(df.skew(numeric_only=True))

# Outliers
np.random.seed(42)
data = np.random.normal(30, 5, 20).round(1)
df_sym = pd.DataFrame({"Value": data[data > 0]})
print(df_sym["Value"].mean(), df_sym["Value"].median(), df_sym["Value"].skew())

df_high = df_sym.copy()
df_high.loc[len(df_high)] = 100
print(df_high["Value"].mean(), df_high["Value"].median(), df_high["Value"].skew())

df_low = df_sym.copy()
df_low.loc[len(df_low)] = 5
print(df_low["Value"].mean(), df_low["Value"].median(), df_low["Value"].skew())

# Normal Distribution
mu, sigma = 0.5, 0.1
s = np.random.normal(mu, sigma, 1000)
_, bins, _ = plt.hist(s, 20, density=True)
plt.plot(bins, 1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-((bins - mu) ** 2) / (2 * sigma ** 2)))
plt.show()

for mu, sigma in [(0, 1), (5, 0.5), (-2, 2)]:
    s = np.random.normal(mu, sigma, 1000)
    plt.hist(s, bins=30, density=True)
    plt.title(f"mu={mu}, sigma={sigma}")
    plt.show()

# Correlation
iris = sns.load_dataset("iris")
sns.pairplot(iris, kind="scatter")
plt.show()

corr = iris.corr(numeric_only=True)
print(corr)
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.show()
