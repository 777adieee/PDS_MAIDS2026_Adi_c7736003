import pandas as pd
import seaborn as sns

df = sns.load_dataset("tips")
print(df.head())

# Task 1
print(df.shape)
print(df.columns)
print(df.dtypes)
df.info()

# Task 2
print(df[["total_bill", "tip", "day", "time"]].head())
print(df.iloc[0])
print(df.iloc[10:20])
print(df.loc[0:5, ["total_bill", "tip"]])

print(df.tail())
print(df.loc[20:30, ["total_bill", "size"]])

# Task 4
print(df[df["day"] == "Sun"])
print(df[(df["day"] == "Sun") & (df["total_bill"] > 20)])
print(df.query("day == 'Sun' and total_bill > 20"))

dinner_gt_25 = df[(df["time"] == "Dinner") & (df["total_bill"] > 25)]
print(dinner_gt_25)
print(len(dinner_gt_25))

# Part 5
print(df.describe())
print(df.groupby("day", observed=False)["tip"].mean())
print(df.groupby("sex", observed=False)[["total_bill", "tip"]].mean())

print(df.groupby("day", observed=False)["tip"].mean().idxmax())
print(df.groupby("time", observed=False)["total_bill"].mean().idxmax())
