import pickle
import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
from preprocess import clean_tabular, encode_features

with open("rideshare_model.pkl", "rb") as f:
    saved = pickle.load(f)  # load saved model

model = saved["model"]  # trained model
feature_cols = saved["features"]  # expected columns
defaults = saved["defaults"]  # default medians

LOCATIONS = ["Back Bay", "Beacon Hill", "Boston University", "Fenway", "Financial District", "Haymarket Square", "North End", "North Station", "Northeastern University", "South Station", "Theatre District", "West End"]  # pickup/dropoff options
SERVICES = ["UberX", "UberXL", "UberPool", "Black", "Black SUV", "WAV", "Lyft", "Lyft XL", "Shared", "Lux", "Lux Black", "Lux Black XL"]  # ride types
WEATHER = ["Clear", "Partly Cloudy", "Mostly Cloudy", "Overcast", "Light Rain", "Rain", "Drizzle", "Possible Drizzle", "Foggy"]  # weather options


def predict_single(cab_type, service_name, source, destination, distance, surge_multiplier, hour, temperature, short_summary):
    row = {col: defaults.get(col, 0.0) for col in feature_cols}  # start with defaults
    row.update({"distance": distance, "surge_multiplier": surge_multiplier, "hour": hour, "temperature": temperature})  # set numeric inputs

    for col in [f"cab_type_{cab_type}", f"name_{service_name}", f"source_{source}", f"destination_{destination}", f"short_summary_{short_summary}"]:
        if col in row:
            row[col] = 1.0  # set selected categories

    pred = float(model.predict(pd.DataFrame([row])[feature_cols])[0])  # predict price
    return f"${max(pred, 2.50):.2f}"  # return formatted price


def predict_batch(csv_file):
    cleaned = clean_tabular(pd.read_csv(csv_file.name, low_memory=False), is_train=False)  # clean uploaded csv
    X_batch = encode_features(cleaned).reindex(columns=feature_cols, fill_value=0)  # align columns
    cleaned["Predicted_Price"] = model.predict(X_batch).round(2)  # add predictions

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(cleaned["Predicted_Price"], bins=20)  # price histogram
    ax.set_title("Predicted Prices")
    plt.tight_layout()
    return cleaned.head(50), fig  # return table and chart


single_tab = gr.Interface(
    fn=predict_single,
    inputs=[
        gr.Dropdown(["Uber", "Lyft"], value="Uber", label="Cab Type"),
        gr.Dropdown(SERVICES, value="UberX", label="Service"),
        gr.Dropdown(LOCATIONS, value="Financial District", label="Source"),
        gr.Dropdown(LOCATIONS, value="Back Bay", label="Destination"),
        gr.Number(value=2.2, label="Distance"),
        gr.Slider(1.0, 2.5, step=0.25, value=1.0, label="Surge"),
        gr.Slider(0, 23, step=1, value=17, label="Hour"),
        gr.Number(value=40.0, label="Temperature"),
        gr.Dropdown(WEATHER, value="Clear", label="Weather"),
    ],
    outputs=gr.Textbox(label="Predicted Price"),
)  # single ride tab

batch_tab = gr.Interface(
    fn=predict_batch,
    inputs=gr.File(label="Upload CSV"),
    outputs=[gr.Dataframe(), gr.Plot()],
)  # batch csv tab

app = gr.TabbedInterface([single_tab, batch_tab], ["Single", "Batch"])  # combine tabs

if __name__ == "__main__":
    app.launch()  # start web app
