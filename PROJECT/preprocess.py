import numpy as np
import pandas as pd

SELECTED_COLS = ["hour", "day", "month", "source", "destination", "cab_type", "name", "distance", "surge_multiplier", "temperature", "precipIntensity", "humidity", "windSpeed", "visibility", "pressure", "cloudCover", "short_summary"]  # columns to keep
CAT_COLS = ["cab_type", "name", "source", "destination", "short_summary"]  # text columns


def clean_tabular(df, is_train=True):
    df = df.drop_duplicates().copy()  # remove duplicate rows

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "NA": np.nan, "na": np.nan, "?": np.nan})  # clean text nulls

    if is_train and "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce")  # convert price to number
        df = df[df["price"] > 0]  # keep valid prices

    keep = SELECTED_COLS + (["price"] if is_train and "price" in df.columns else [])  # target columns
    df = df[[c for c in keep if c in df.columns]].copy()  # filter columns

    df.loc[df["temperature"] <= 0, "temperature"] = np.nan  # mark invalid temp
    df = df[df["distance"] > 0]  # keep positive distance

    for col in df.select_dtypes(include="number").columns:
        if col != "price":
            df[col] = df[col].fillna(df[col].median())  # fill numeric nulls

    if "name" in df.columns and "cab_type" in df.columns:
        df["name"] = df.groupby("cab_type")["name"].transform(lambda s: s.fillna(s.mode()[0]))  # fill service name

    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])  # fill text nulls

    return df


def encode_features(df):
    return pd.get_dummies(df, columns=[c for c in CAT_COLS if c in df.columns], drop_first=True, dtype=int)  # one-hot encode


if __name__ == "__main__":
    raw = pd.read_csv("TaxiRideShare.csv", low_memory=False)  # load raw data
    cleaned = clean_tabular(raw, is_train=True)  # clean data
    encoded = encode_features(cleaned)  # encode text columns
    cleaned.to_csv("cleaned_rideshare.csv", index=False)  # save cleaned csv
    print("Raw:", raw.shape, "| Cleaned:", cleaned.shape, "| Encoded:", encoded.shape)  # print shapes
    print("Nulls:", encoded.isnull().sum().sum())  # check remaining nulls
