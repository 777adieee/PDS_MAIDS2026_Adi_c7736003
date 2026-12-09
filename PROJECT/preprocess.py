# Ride Share Price Prediction - Data Preprocessing
import numpy as np
import pandas as pd

SELECTED_COLS = ["hour", "day", "month", "source", "destination", "cab_type", "name", "distance", "surge_multiplier", "temperature", "precipIntensity", "humidity", "windSpeed", "visibility", "pressure", "cloudCover", "short_summary"]

CAT_COLS = ["cab_type", "name", "source", "destination", "short_summary"]


def load_raw(filepath="TaxiRideShare.csv"):
    """Load the raw ride-share dataset."""
    return pd.read_csv(filepath, low_memory=False)


def clean_tabular(df, is_train=True):
    """Clean corrupted tokens, structural nulls, sensor errors, and select features."""
    df = df.copy()
    df = df.drop_duplicates()

    # Strip whitespace and replace invalid text tokens with NaN
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"nan": np.nan, "NA": np.nan, "na": np.nan, "?": np.nan})

    if is_train and "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        # Drop rows with missing/unquoted price (e.g. metered Taxi rows and '?' entries)
        df = df.dropna(subset=["price"])
        df = df[df["price"] > 0]

    keep_cols = SELECTED_COLS + (["price"] if is_train and "price" in df.columns else [])
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # Fix corrupted sensor zero in temperature (0.0 F in Nov-Dec weather logs)
    if "temperature" in df.columns:
        df.loc[df["temperature"] <= 0, "temperature"] = np.nan

    if "distance" in df.columns:
        df = df[df["distance"] > 0]

    # Impute remaining numeric nulls with median and categorical nulls with mode
    for col in df.select_dtypes(include="number").columns:
        if col != "price":
            df[col] = df[col].fillna(df[col].median())

    if "name" in df.columns and "cab_type" in df.columns and df["name"].isnull().any():
        df["name"] = df.groupby("cab_type")["name"].transform(lambda s: s.fillna(s.mode()[0]))

    for col in CAT_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_features(df):
    """One-hot encode categorical predictors for machine learning."""
    present_cats = [c for c in CAT_COLS if c in df.columns]
    return pd.get_dummies(df, columns=present_cats, drop_first=True, dtype=int)


def load_and_clean(filepath="TaxiRideShare.csv"):
    """Load raw CSV and return cleaned, encoded DataFrame ready for modelling."""
    raw_df = load_raw(filepath)
    clean_df = clean_tabular(raw_df, is_train=True)
    return encode_features(clean_df)


if __name__ == "__main__":
    raw = load_raw()
    cleaned_tab = clean_tabular(raw, is_train=True)
    encoded = encode_features(cleaned_tab)
    cleaned_tab.to_csv("cleaned_rideshare.csv", index=False)
    print("Raw shape:", raw.shape)
    print("Cleaned tabular shape:", cleaned_tab.shape)
    print("Encoded modelling shape:", encoded.shape)
    print("Remaining nulls:", encoded.isnull().sum().sum())
