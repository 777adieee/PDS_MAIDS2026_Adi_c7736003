import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocess import load_and_clean


def evaluate_model(name, model, X_test, y_test):
    """Return classification metrics for a fitted model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }


def train_and_save(filepath="Financial_Transactions.csv"):
    """Train models, tune Random Forest, save charts and best model."""
    os.makedirs("charts", exist_ok=True)
    df = load_and_clean(filepath)

    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model 1: Logistic Regression
    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr_model.fit(X_train, y_train)

    # Model 2: Decision Tree
    dt_model = DecisionTreeClassifier(max_depth=10, random_state=42)
    dt_model.fit(X_train, y_train)

    # Model 3: Random Forest with GridSearchCV
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [10, None],
        "min_samples_split": [2, 5],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid,
        cv=3,
        scoring="f1",
    )
    grid.fit(X_train, y_train)
    rf_model = grid.best_estimator_
    print("Best Random Forest params:", grid.best_params_)

    models = {
        "Logistic Regression": lr_model,
        "Decision Tree": dt_model,
        "Random Forest (Tuned)": rf_model,
    }

    results = [evaluate_model(name, m, X_test, y_test) for name, m in models.items()]
    results_df = pd.DataFrame(results).set_index("Model")
    print("\nModel Comparison:")
    print(results_df.round(4))

    best_name = results_df["F1"].idxmax()
    best_model = models[best_name]
    print(f"\nBest model selected: {best_name}")

    # Confusion Matrix for best model
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("charts/confusion_matrix.png")
    plt.close()

    # ROC Curve Comparison
    plt.figure(figsize=(7, 5))
    for name, m in models.items():
        y_prob = m.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("charts/roc_curve.png")
    plt.close()

    # Feature Importance (Random Forest)
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values()
    plt.figure(figsize=(8, 5))
    importances.plot(kind="barh")
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("charts/feature_importance.png")
    plt.close()

    # Serialize best model and feature names
    with open("fraud_model.pkl", "wb") as f:
        pickle.dump({"model": best_model, "features": list(X.columns)}, f)
    print("Saved fraud_model.pkl and evaluation charts to charts/")


if __name__ == "__main__":
    train_and_save()
