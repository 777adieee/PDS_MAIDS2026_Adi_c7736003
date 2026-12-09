# Ride Share Price Prediction - Exploratory Data Analysis
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocess import clean_tabular, load_raw


def run_eda(filepath="TaxiRideShare.csv"):
    """Print statistical summary (MCT) and save demand/pricing EDA charts."""
    os.makedirs("charts", exist_ok=True)
    df = clean_tabular(load_raw(filepath), is_train=True)

    num_cols = ["price", "distance", "surge_multiplier", "hour", "temperature", "precipIntensity", "humidity", "windSpeed", "visibility", "pressure"]
    stats = pd.DataFrame({
        "mean": df[num_cols].mean(),
        "median": df[num_cols].median(),
        "mode": df[num_cols].mode().iloc[0],
        "std": df[num_cols].std(),
        "skewness": df[num_cols].skew(),
    })
    print("Statistical Summary (MCT & Dispersion):")
    print(stats.round(3))

    print("\nRide Count & Price by Cab Type:")
    print(df.groupby("cab_type")["price"].agg(["count", "mean", "median"]).round(2))

    print("\nMean & Median Price by Service Tier:")
    print(df.groupby(["cab_type", "name"])["price"].agg(["count", "mean", "median"]).sort_values("mean", ascending=False).round(2))

    # Chart 1: Price Distribution by Service Tier
    order = df.groupby("name")["price"].median().sort_values().index
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x="name", y="price", hue="cab_type", order=order)
    plt.xticks(rotation=35, ha="right")
    plt.title("Ride Price Distribution by Service Tier and Platform")
    plt.xlabel("Service Tier")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.savefig("charts/price_by_service.png")
    plt.close()

    # Chart 2: Distance vs Price by Surge Multiplier
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="distance", y="price", hue="surge_multiplier", palette="viridis", alpha=0.6)
    plt.title("Distance vs Ride Price Coloured by Surge Multiplier")
    plt.xlabel("Distance (miles)")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.savefig("charts/distance_vs_price.png")
    plt.close()

    # Chart 3: Hourly Ride Demand by Platform
    plt.figure(figsize=(9, 4.5))
    sns.countplot(data=df, x="hour", hue="cab_type")
    plt.title("Hourly Ride Demand (Uber vs Lyft)")
    plt.xlabel("Hour of Day (0-23)")
    plt.ylabel("Number of Rides")
    plt.tight_layout()
    plt.savefig("charts/hourly_demand.png")
    plt.close()

    # Chart 4: Numeric Correlation Heatmap
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Correlation Heatmap of Ride and Weather Features")
    plt.tight_layout()
    plt.savefig("charts/correlation_heatmap.png")
    plt.close()

    print("\nEDA charts saved to charts/")


if __name__ == "__main__":
    run_eda()
