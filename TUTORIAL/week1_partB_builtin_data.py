# Task 1
import pandas as pd
import seaborn as sns

# Task 2
iris = sns.load_dataset("iris")
print(iris.head())

# Task 3
print(iris.shape)
print(iris.columns)
print(iris.dtypes)
iris.info()

# Task 4
print(iris.iloc[0])
print(iris.iloc[10:20])
print(iris[["sepal_length", "petal_length"]])

# Task 5
setosa = iris[iris["species"] == "setosa"]
sepal_gt_5 = iris[iris["sepal_length"] > 5]
combined = iris[(iris["species"] == "setosa") & (iris["sepal_length"] > 5)]

print(len(setosa))
print(len(sepal_gt_5))
print(len(combined))

# Task 6
print(iris.isna().sum())
