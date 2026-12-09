# Ride Share Price Prediction - Gradio Web Application
import pickle

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

from preprocess import clean_tabular, encode_features

with open("rideshare_model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
feature_cols = saved["features"]
defaults = saved["defaults"]

LOCATIONS = ["Back Bay", "Beacon Hill", "Boston University", "Fenway", "Financial District", "Haymarket Square", "North End", "North Station", "Northeastern University", "South Station", "Theatre District", "West End"]
SERVICES = ["UberX", "UberXL", "UberPool", "Black", "Black SUV", "WAV", "Lyft", "Lyft XL", "Shared", "Lux", "Lux Black", "Lux Black XL"]
WEATHER = ["Clear", "Partly Cloudy", "Mostly Cloudy", "Overcast", "Light Rain", "Rain", "Drizzle", "Possible Drizzle", "Foggy"]


def predict_single(cab_type, service_name, source, destination, distance, surge_multiplier, hour, temperature, short_summary):
    """Predict ride price for a single trip request."""
    row = {col: 0.0 for col in feature_cols}
    for col, val in defaults.items():
        if col in row:
            row[col] = val

    row["distance"] = distance
    row["surge_multiplier"] = surge_multiplier
    row["hour"] = hour
    row["temperature"] = temperature

    for col_name in [f"cab_type_{cab_type}", f"name_{service_name}", f"source_{source}", f"destination_{destination}", f"short_summary_{short_summary}"]:
        if col_name in row:
            row[col_name] = 1.0

    input_df = pd.DataFrame([row])[feature_cols]
    pred = float(model.predict(input_df)[0])
    return f"Estimated Fare: ${max(pred, 2.50):.2f}"


def predict_batch(csv_file):
    """Predict ride prices for multiple trips from an uploaded CSV file."""
    raw_df = pd.read_csv(csv_file.name, low_memory=False)
    cleaned = clean_tabular(raw_df, is_train=False)
    encoded = encode_features(cleaned)
    X_batch = encoded.reindex(columns=feature_cols, fill_value=0)

    preds = model.predict(X_batch).round(2)
    out_df = cleaned.copy()
    out_df["Predicted_Price"] = preds

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(preds, bins=25, color="steelblue", edgecolor="white")
    ax.set_title("Predicted Ride Price Distribution")
    ax.set_xlabel("Predicted Price (USD)")
    ax.set_ylabel("Ride Count")
    plt.tight_layout()

    return out_df.head(50), fig


single_tab = gr.Interface(
    fn=predict_single,
    inputs=[
        gr.Dropdown(["Uber", "Lyft"], label="Platform (Cab Type)", value="Uber"),
        gr.Dropdown(SERVICES, label="Service Tier", value="UberX"),
        gr.Dropdown(LOCATIONS, label="Pickup Location (Source)", value="Financial District"),
        gr.Dropdown(LOCATIONS, label="Drop-off Location (Destination)", value="Back Bay"),
        gr.Number(label="Distance (miles)", value=2.2),
        gr.Slider(1.0, 2.5, step=0.25, value=1.0, label="Surge Multiplier"),
        gr.Slider(0, 23, step=1, value=17, label="Hour of Day (0-23)"),
        gr.Number(label="Temperature (F)", value=40.0),
        gr.Dropdown(WEATHER, label="Weather Summary", value="Clear"),
    ],
    outputs=gr.Textbox(label="Predicted Ride Fare"),
    title="Single Ride Fare Estimator",
)

batch_tab = gr.Interface(
    fn=predict_batch,
    inputs=gr.File(label="Upload Ride Requests CSV"),
    outputs=[
        gr.Dataframe(label="Predicted Fares (First 50 Rows)"),
        gr.Plot(label="Predicted Fare Distribution"),
    ],
    title="Batch Ride Fare Predictor",
)

app = gr.TabbedInterface([single_tab, batch_tab], ["Single Ride Prediction", "Batch CSV Prediction"])

if __name__ == "__main__":
    app.launch()
