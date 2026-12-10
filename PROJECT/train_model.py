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

os.makedirs("charts", exist_ok=True)
clean_df = clean_tabular(pd.read_csv("TaxiRideShare.csv", low_memory=False), is_train=True)
encoded_df = encode_features(clean_df)

X = encoded_df.drop(columns=["price"])
y = encoded_df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
lr = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(X_train, y_train)
gb = GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42).fit(X_train, y_train)

grid = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    {"n_estimators": [50, 100], "max_depth": [15, None], "min_samples_split": [2, 5]},
    cv=3,
    scoring="r2",
).fit(X_train, y_train)
rf = grid.best_estimator_
print("Best RF params:", grid.best_params_)

models = {"Linear Regression": lr, "Gradient Boosting": gb, "Random Forest": rf}
rows = []
for name, m in models.items():
    pred = m.predict(X_test)
    rows.append({"Model": name, "RMSE": np.sqrt(mean_squared_error(y_test, pred)), "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)})

results_df = pd.DataFrame(rows).set_index("Model")
print(results_df.round(4))

best_name = results_df["R2"].idxmax()
best_model = models[best_name]
print("Best model:", best_name)

importances = pd.Series(gb.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances.head(10).round(4))

# Chart 1
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
results_df["RMSE"].plot(kind="bar", ax=axes[0], title="RMSE")
results_df["R2"].plot(kind="bar", ax=axes[1], title="R2")
plt.tight_layout()
plt.savefig("charts/model_comparison.png")
plt.close()

# Chart 2
y_pred = best_model.predict(X_test)
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("charts/actual_vs_predicted.png")
plt.close()

# Chart 3
plt.figure(figsize=(8, 5))
importances.head(15).sort_values().plot(kind="barh")
plt.title("Top 15 Feature Importances")
plt.tight_layout()
plt.savefig("charts/feature_importance.png")
plt.close()

defaults = clean_df.drop(columns=["price"]).select_dtypes(include="number").median().to_dict()
with open("rideshare_model.pkl", "wb") as f:
    pickle.dump({"model": best_model, "features": list(X.columns), "defaults": defaults}, f)
