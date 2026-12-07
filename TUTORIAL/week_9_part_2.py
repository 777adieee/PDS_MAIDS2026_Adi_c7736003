import pickle

import pandas as pd
from sklearn import model_selection
from sklearn.linear_model import LinearRegression

air_df = pd.read_csv("AirQualityUCI.csv", sep=";", decimal=",")
air_df = air_df.dropna(axis=1, how="all").dropna()

X = air_df[["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]]
y = air_df["CO(GT)"]

X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

filename = "air_quality_model.pkl"
with open(filename, "wb") as f:
    pickle.dump(model, f)

with open(filename, "rb") as f:
    loaded_model = pickle.load(f)

print(loaded_model.score(X_test, y_test))
