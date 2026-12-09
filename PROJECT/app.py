import pickle

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

from preprocess import clean_data

with open("fraud_model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
feature_cols = saved["features"]


def predict_single(
    step,
    tx_type,
    amount,
    amount_category,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest,
    is_merchant_dest,
):
    """Predict fraud for a single transaction."""
    row = {col: 0 for col in feature_cols}
    row["step"] = step
    row["amount"] = amount
    row["oldbalanceOrg"] = oldbalanceOrg
    row["newbalanceOrig"] = newbalanceOrig
    row["oldbalanceDest"] = oldbalanceDest
    row["newbalanceDest"] = newbalanceDest
    row["is_merchant_dest"] = int(is_merchant_dest)

    type_col = f"type_{tx_type}"
    if type_col in row:
        row[type_col] = 1

    cat_col = f"Amount Category_{amount_category}"
    if cat_col in row:
        row[cat_col] = 1

    input_df = pd.DataFrame([row])[feature_cols]
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    label = "FRAUDULENT" if pred == 1 else "LEGITIMATE"
    return f"{label} (Fraud Probability: {prob:.2%})"


def predict_batch(csv_file):
    """Predict fraud for multiple transactions from an uploaded CSV file."""
    raw_df = pd.read_csv(csv_file.name)
    cleaned = clean_data(raw_df)
    X_batch = cleaned.reindex(columns=feature_cols, fill_value=0)

    preds = model.predict(X_batch)
    probs = model.predict_proba(X_batch)[:, 1]

    out_df = raw_df.copy()
    out_df["Predicted_isFraud"] = preds
    out_df["Fraud_Probability"] = probs.round(4)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    pd.Series(preds).value_counts().rename({0: "Legitimate", 1: "Fraud"}).plot(
        kind="bar", color=["steelblue", "crimson"], ax=ax
    )
    ax.set_title("Batch Prediction Summary")
    ax.set_ylabel("Count")
    plt.tight_layout()

    return out_df.head(50), fig


single_tab = gr.Interface(
    fn=predict_single,
    inputs=[
        gr.Number(label="Step (Hour)", value=1),
        gr.Dropdown(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], label="Transaction Type", value="TRANSFER"),
        gr.Number(label="Amount", value=10000.0),
        gr.Dropdown(["Low", "Medium", "High"], label="Amount Category", value="Medium"),
        gr.Number(label="Old Balance (Origin)", value=10000.0),
        gr.Number(label="New Balance (Origin)", value=0.0),
        gr.Number(label="Old Balance (Dest)", value=0.0),
        gr.Number(label="New Balance (Dest)", value=0.0),
        gr.Checkbox(label="Destination is Merchant (M...)", value=False),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Single Transaction Fraud Check",
)

batch_tab = gr.Interface(
    fn=predict_batch,
    inputs=gr.File(label="Upload Transactions CSV"),
    outputs=[
        gr.Dataframe(label="Predictions (First 50 Rows)"),
        gr.Plot(label="Prediction Summary"),
    ],
    title="Batch Transaction Fraud Check",
)

app = gr.TabbedInterface([single_tab, batch_tab], ["Single Prediction", "Batch Prediction"])

if __name__ == "__main__":
    app.launch()
