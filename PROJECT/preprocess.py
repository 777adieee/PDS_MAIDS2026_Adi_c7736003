import numpy as np
import pandas as pd


def load_raw(filepath="Financial_Transactions.csv"):
    """Load the raw financial transactions dataset."""
    return pd.read_csv(filepath)


def clean_data(df):
    """Clean missing values, negative balances, and engineer basic features."""
    df = df.copy()
    df = df.drop_duplicates()

    # Replace impossible negative balances with NaN so they are imputed
    balance_cols = [
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    for col in balance_cols:
        df.loc[df[col] < 0, col] = np.nan

    # Impute missing numeric values with median
    num_cols = ["amount"] + balance_cols
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Impute missing categorical values with mode
    for col in ["type", "Amount Category"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Extract merchant flag from destination ID before dropping raw IDs
    df["is_merchant_dest"] = df["nameDest"].str.startswith("M").astype(int)
    df = df.drop(columns=["nameOrig", "nameDest"])

    # One-hot encode categorical columns
    df = pd.get_dummies(df, columns=["type", "Amount Category"], drop_first=True, dtype=int)
    return df


def load_and_clean(filepath="Financial_Transactions.csv"):
    """Load raw data and return cleaned DataFrame ready for modelling."""
    raw_df = load_raw(filepath)
    return clean_data(raw_df)


if __name__ == "__main__":
    raw = load_raw()
    cleaned = clean_data(raw)
    cleaned.to_csv("cleaned_transactions.csv", index=False)
    print("Raw shape:", raw.shape)
    print("Cleaned shape:", cleaned.shape)
    print("Remaining nulls:", cleaned.isnull().sum().sum())
