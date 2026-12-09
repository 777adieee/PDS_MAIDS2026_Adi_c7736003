import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocess import load_and_clean, load_raw


def run_eda(filepath="Financial_Transactions.csv"):
    """Print statistical summary and save EDA charts."""
    os.makedirs("charts", exist_ok=True)
    raw_df = load_raw(filepath)
    clean_df = load_and_clean(filepath)

    # Measure of Central Tendency and Dispersion
    num_cols = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    stats = pd.DataFrame({
        "mean": clean_df[num_cols].mean(),
        "median": clean_df[num_cols].median(),
        "mode": clean_df[num_cols].mode().iloc[0],
        "std": clean_df[num_cols].std(),
        "skewness": clean_df[num_cols].skew(),
    })
    print("Statistical Summary (MCT & Dispersion):")
    print(stats.round(2))

    print("\nFraud Count:")
    print(raw_df["isFraud"].value_counts())

    print("\nFraud Rate by Transaction Type:")
    print(raw_df.groupby("type")["isFraud"].mean().round(4))

    # Chart 1: Fraud vs Legitimate by Transaction Type
    plt.figure(figsize=(8, 5))
    sns.countplot(data=raw_df, x="type", hue="isFraud")
    plt.title("Transaction Type vs Fraud Status")
    plt.xlabel("Transaction Type")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("charts/fraud_by_type.png")
    plt.close()

    # Chart 2: Transaction Amount Distribution (log scale)
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=raw_df, x="isFraud", y="amount")
    plt.yscale("log")
    plt.title("Transaction Amount by Fraud Status (Log Scale)")
    plt.xlabel("isFraud (0 = Legit, 1 = Fraud)")
    plt.ylabel("Amount (log)")
    plt.tight_layout()
    plt.savefig("charts/amount_distribution.png")
    plt.close()

    # Chart 3: Correlation Heatmap
    plt.figure(figsize=(10, 7))
    sns.heatmap(clean_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("charts/correlation_heatmap.png")
    plt.close()

    print("\nEDA charts saved to charts/")


if __name__ == "__main__":
    run_eda()
