# Ride Share Price Prediction - Model Training and Evaluation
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

from preprocess import clean_tabular, encode_features, load_raw


def evaluate_model(name, model, X_test, y_test):
    """Return regression metrics (RMSE, MAE, R2) for a fitted model."""
    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    return {
        "Model": name,
        "RMSE": rmse,
        "MAE": mean_absolute_error(y_test, y_pred),
        "R2": r2_score(y_test, y_pred),
    }


def train_and_save(filepath="TaxiRideShare.csv"):
    """Train regression models, tune Random Forest, save charts and best model."""
    os.makedirs("charts", exist_ok=True)
    clean_df = clean_tabular(load_raw(filepath), is_train=True)
    encoded_df = encode_features(clean_df)

    X = encoded_df.drop(columns=["price"])
    y = encoded_df["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model 1: Linear Regression
    lr_model = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    lr_model.fit(X_train, y_train)

    # Model 2: Gradient Boosting Regressor
    gb_model = GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42)
    gb_model.fit(X_train, y_train)

    # Model 3: Random Forest Regressor with GridSearchCV
    param_grid = {"n_estimators": [50, 100], "max_depth": [15, None], "min_samples_split": [2, 5]}
    grid = GridSearchCV(RandomForestRegressor(random_state=42, n_jobs=-1), param_grid, cv=3, scoring="r2")
    grid.fit(X_train, y_train)
    rf_model = grid.best_estimator_
    print("Best Random Forest params:", grid.best_params_)

    models = {
        "Linear Regression": lr_model,
        "Gradient Boosting": gb_model,
        "Random Forest (Tuned)": rf_model,
    }

    results = [evaluate_model(name, m, X_test, y_test) for name, m in models.items()]
    results_df = pd.DataFrame(results).set_index("Model")
    print("\nModel Comparison:")
    print(results_df.round(4))

    best_name = results_df["R2"].idxmax()
    best_model = models[best_name]
    print(f"\nBest model selected: {best_name}")

    # Top 15 factors influencing price
    tree_ref = best_model if hasattr(best_model, "feature_importances_") else rf_model
    importances = pd.Series(tree_ref.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 10 Factors Influencing Price:")
    print(importances.head(10).round(4))

    # Chart 1: Model Performance Comparison (RMSE & R2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    results_df["RMSE"].plot(kind="bar", ax=axes[0], color="steelblue", title="Test RMSE (Lower is Better)")
    axes[0].set_ylabel("RMSE (USD)")
    axes[0].tick_params(axis="x", rotation=20)
    results_df["R2"].plot(kind="bar", ax=axes[1], color="seagreen", title="Test R^2 Score (Higher is Better)")
    axes[1].set_ylabel("R^2")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig("charts/model_comparison.png")
    plt.close()

    # Chart 2: Actual vs Predicted Prices
    y_pred_best = best_model.predict(X_test)
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y_test, y_pred_best, alpha=0.35, color="royalblue")
    lims = [min(y_test.min(), y_pred_best.min()), max(y_test.max(), y_pred_best.max())]
    plt.plot(lims, lims, "r--", label="Ideal Fit (y = x)")
    plt.xlabel("Actual Price (USD)")
    plt.ylabel("Predicted Price (USD)")
    plt.title(f"Actual vs Predicted Ride Price ({best_name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("charts/actual_vs_predicted.png")
    plt.close()

    # Chart 3: Top 15 Feature Importances
    plt.figure(figsize=(8.5, 5.5))
    importances.head(15).sort_values().plot(kind="barh", color="darkorange")
    plt.title("Top 15 Factors Influencing Ride Price")
    plt.xlabel("Relative Importance")
    plt.tight_layout()
    plt.savefig("charts/feature_importance.png")
    plt.close()

    # Save best model, feature columns, and median defaults via pickle
    num_defaults = clean_df.drop(columns=["price"]).select_dtypes(include="number").median().to_dict()
    with open("rideshare_model.pkl", "wb") as f:
        pickle.dump({"model": best_model, "features": list(X.columns), "defaults": num_defaults}, f)
    print("\nSaved rideshare_model.pkl and evaluation charts to charts/")


if __name__ == "__main__":
    train_and_save()
