import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from preprocess import clean_tabular

os.makedirs("charts", exist_ok=True)
df = clean_tabular(pd.read_csv("TaxiRideShare.csv", low_memory=False), is_train=True)

num_cols = ["price", "distance", "surge_multiplier", "hour", "temperature", "precipIntensity", "humidity", "windSpeed", "visibility", "pressure"]
stats = pd.DataFrame({
    "mean": df[num_cols].mean(),
    "median": df[num_cols].median(),
    "mode": df[num_cols].mode().iloc[0],
    "std": df[num_cols].std(),
    "skewness": df[num_cols].skew(),
})
print(stats.round(3))
print(df.groupby("cab_type")["price"].agg(["count", "mean", "median"]).round(2))
print(df.groupby(["cab_type", "name"])["price"].agg(["count", "mean", "median"]).sort_values("mean", ascending=False).round(2))

# Chart 1
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="name", y="price", hue="cab_type")
plt.xticks(rotation=35)
plt.title("Price by Service Tier")
plt.tight_layout()
plt.savefig("charts/price_by_service.png")
plt.close()

# Chart 2
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="distance", y="price", hue="surge_multiplier", alpha=0.6)
plt.title("Distance vs Price")
plt.tight_layout()
plt.savefig("charts/distance_vs_price.png")
plt.close()

# Chart 3
plt.figure(figsize=(9, 4.5))
sns.countplot(data=df, x="hour", hue="cab_type")
plt.title("Hourly Demand")
plt.tight_layout()
plt.savefig("charts/hourly_demand.png")
plt.close()

# Chart 4
plt.figure(figsize=(9, 7))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("charts/correlation_heatmap.png")
plt.close()
