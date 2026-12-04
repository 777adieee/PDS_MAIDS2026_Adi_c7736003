import pandas as pd
import seaborn as sns

df = sns.load_dataset("titanic")

# Task 1
print(df.shape)
print(df.columns)
print(df.head())

# Task 2
print(df.isna().sum())
df["age"] = df["age"].fillna(df["age"].median())

# Task 3
print(df.groupby("sex")["survived"].mean())
print(df.groupby("class")["survived"].mean())
print(df.groupby("embark_town")["survived"].mean())

# Task 4
print(len(df[(df["sex"] == "female") & (df["class"] == "First")]))
print(df[df["age"] < 16]["survived"].mean())
print(df[(df["sex"] == "male") & (df["class"] == "Third")]["survived"].mean())

# Task 5
df["age_group"] = "adult"
df.loc[df["age"] < 16, "age_group"] = "child"
print(df.groupby("age_group")["survived"].mean())

# Task 6
summary = df.groupby(["class", "sex"])["survived"].agg(["count", "mean"])
print(summary.sort_values("mean", ascending=False))

# Task 7
report = df.groupby(["sex", "class"])["survived"].agg(
    passenger_count="count", survival_rate="mean"
).reset_index()
report = report.sort_values("survival_rate", ascending=False)
print(report)
