import pandas as pd
import numpy as np

print("=" * 60)
product_df = pd.DataFrame(
    [['ebook', 2000], ['plants', 6000], ['pencil', 3000]],
    index=[1, 2, 3],
    columns=['product', 'unit_sold']
)
print(product_df)

print("=" * 60)
product_df = pd.DataFrame({'product': ['e-book', 'plants', 'Pencil'], 'unit_sold': [2000, 5000, 3000]})
print(product_df)

print("=" * 60)
products = np.array([['', 'product', 'unit_sold'], [1, 'E-book', 2000], [2, 'Plants', 6000], [3, 'Pencil', 3000]])
product_pf = pd.DataFrame(data=products[1:, 1:], index=products[1:, 0], columns=products[0, 1:])
print(product_pf)

print("=" * 60)
df = pd.read_csv('dirtydata.csv')
print(df.head(10))

print("=" * 60)
print(df.info())
print(df.isna().sum())
print(df.duplicated())

print("=" * 60)
print(df.dropna().to_string())

print("=" * 60)
print(df['Calories'].fillna(130))

print("=" * 60)
print(df['Calories'].fillna(df['Calories'].mean()))
print(df['Calories'].fillna(df['Calories'].median()))
print(df['Calories'].fillna(df['Calories'].mode()[0]))

print("=" * 60)
df['Date'] = pd.to_datetime(df['Date'], format='mixed')
df.dropna(subset=['Date'], inplace=True)
print(df.to_string())

print("=" * 60)
df.loc[7, 'Duration'] = 45
for x in df.index:
    if df.loc[x, 'Duration'] > 120:
        df.loc[x, 'Duration'] = 120
print(df.to_string())

print("=" * 60)
print(df.duplicated())
df.drop_duplicates(inplace=True)
print(df.to_string())
