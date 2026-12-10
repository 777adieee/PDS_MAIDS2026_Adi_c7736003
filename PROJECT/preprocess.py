import numpy as np
import pandas as pd

SELECTED_COLS = ["hour", "day", "month", "source", "destination", "cab_type", "name", "distance", "surge_multiplier", "temperature", "precipIntensity", "humidity", "windSpeed", "visibility", "pressure", "cloudCover", "short_summary"]
CAT_COLS = ["cab_type", "name", "source", "destination", "short_summary"]


def clean_tabular(df, is_train=True):
    df = df.drop_duplicates().copy()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "NA": np.nan, "na": np.nan, "?": np.nan})

    if is_train and "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df = df[df["price"] > 0]

    keep = SELECTED_COLS + (["price"] if is_train and "price" in df.columns else [])
    df = df[[c for c in keep if c in df.columns]].copy()

    df.loc[df["temperature"] <= 0, "temperature"] = np.nan
    df = df[df["distance"] > 0]

    for col in df.select_dtypes(include="number").columns:
        if col != "price":
            df[col] = df[col].fillna(df[col].median())

    if "name" in df.columns and "cab_type" in df.columns:
        df["name"] = df.groupby("cab_type")["name"].transform(lambda s: s.fillna(s.mode()[0]))

    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_features(df):
    return pd.get_dummies(df, columns=[c for c in CAT_COLS if c in df.columns], drop_first=True, dtype=int)


if __name__ == "__main__":
    raw = pd.read_csv("TaxiRideShare.csv", low_memory=False)
    cleaned = clean_tabular(raw, is_train=True)
    encoded = encode_features(cleaned)
    cleaned.to_csv("cleaned_rideshare.csv", index=False)
    print("Raw:", raw.shape, "| Cleaned:", cleaned.shape, "| Encoded:", encoded.shape)
    print("Nulls:", encoded.isnull().sum().sum())
