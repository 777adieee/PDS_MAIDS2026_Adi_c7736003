import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from preprocess import clean_tabular, encode_features

os.makedirs("charts", exist_ok=True)  # create charts folder
clean_df = clean_tabular(pd.read_csv("TaxiRideShare.csv", low_memory=False), is_train=True)  # load and clean
encoded_df = encode_features(clean_df)  # encode text columns

X = encoded_df.drop(columns=["price"])  # input features
y = encoded_df["price"]  # target price
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # 80/20 split

lr = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(X_train, y_train)  # train linear regression
gb = GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42).fit(X_train, y_train)  # train gradient boosting

grid = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    {"n_estimators": [50, 100], "max_depth": [15, None], "min_samples_split": [2, 5]},
    cv=3,
    scoring="r2",
).fit(X_train, y_train)  # tune random forest
rf = grid.best_estimator_  # best random forest
print("Best RF params:", grid.best_params_)  # print best params

models = {"Linear Regression": lr, "Gradient Boosting": gb, "Random Forest": rf}  # all models
rows = []
for name, m in models.items():
    pred = m.predict(X_test)  # predict on test set
    rows.append({"Model": name, "RMSE": np.sqrt(mean_squared_error(y_test, pred)), "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)})  # score model

results_df = pd.DataFrame(rows).set_index("Model")  # results table
print(results_df.round(4))

best_name = results_df["R2"].idxmax()  # highest R2 model
best_model = models[best_name]  # select best model
print("Best model:", best_name)

importances = pd.Series(gb.feature_importances_, index=X.columns).sort_values(ascending=False)  # feature importance
print(importances.head(10).round(4))  # top 10 features

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
results_df["RMSE"].plot(kind="bar", ax=axes[0], title="RMSE")  # plot RMSE
results_df["R2"].plot(kind="bar", ax=axes[1], title="R2")  # plot R2
plt.tight_layout()
plt.savefig("charts/model_comparison.png")  # save chart
plt.close()

y_pred = best_model.predict(X_test)  # best model predictions
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, alpha=0.3)  # actual vs predicted
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")  # ideal line
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("charts/actual_vs_predicted.png")  # save chart
plt.close()

plt.figure(figsize=(8, 5))
importances.head(15).sort_values().plot(kind="barh")  # top 15 features
plt.title("Top 15 Feature Importances")
plt.tight_layout()
plt.savefig("charts/feature_importance.png")  # save chart
plt.close()

defaults = clean_df.drop(columns=["price"]).select_dtypes(include="number").median().to_dict()  # default median values
with open("rideshare_model.pkl", "wb") as f:
    pickle.dump({"model": best_model, "features": list(X.columns), "defaults": defaults}, f)  # save model
