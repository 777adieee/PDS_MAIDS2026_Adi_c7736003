import json
import os
from pathlib import Path
import pandas as pd

# Task 1
try:
    df = pd.read_csv("missing_file.csv")
except FileNotFoundError:
    print("File does not exist.")

try:
    df = pd.read_csv("data.csv")
except Exception as e:
    print("Something went wrong:", e)

# Task 2
print(os.getcwd())

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
file_path = data_dir / "data.csv"
pd.DataFrame({"Name": ["Alice", "Bob"], "Score": [85, 90]}).to_csv(file_path, index=False)

df = pd.read_csv(file_path)
print(df)

# Task 3
print(df.shape)
print(df.info())
print(df.isna().sum())
print(df.dtypes)

# Task 4
data = {
    "user": {
        "name": "Alice",
        "scores": [80, 90, 85]
    }
}
print(pd.json_normalize(data))

# Task 5
files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".csv")]
dfs = [pd.read_csv(file) for file in files]

if dfs:
    combined = pd.concat(dfs)
    print(combined)
else:
    print("No CSV files found.")
