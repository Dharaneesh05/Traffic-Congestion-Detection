import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import plotly.graph_objects as go
import folium
from folium.plugins import HeatMap
from dash import Dash, dcc, html, Input, Output
import random
import threading
import time

# Simulated Data Collection
def collect_traffic_data():
    data = {
        "timestamp": pd.date_range(start="2025-04-10 00:00", periods=48, freq="30min"),
        "vehicles": [random.randint(50, 600) for _ in range(48)],
        "speed": [random.uniform(5, 60) for _ in range(48)],
        "weather": [random.choice(["clear", "rain", "fog"]) for _ in range(48)],
        "incidents": [random.choice([0, 1]) for _ in range(48)],
        "lat": [12.9716 + random.uniform(-0.05, 0.05) for _ in range(48)],  # Bengaluru coords
        "lon": [77.5946 + random.uniform(-0.05, 0.05) for _ in range(48)]
    }
    return pd.DataFrame(data)

# Data Preprocessing for LSTM
def preprocess_data(df):
    df["hour"] = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
    df["congestion"] = df["vehicles"] / df["speed"]
    df["weather_clear"] = (df["weather"] == "clear").astype(int)
    df["weather_rain"] = (df["weather"] == "rain").astype(int)
    df["weather_fog"] = (df["weather"] == "fog").astype(int)
    
    features = df[["vehicles", "speed", "hour", "weather_clear", "weather_rain", "weather_fog"]]
    target = df["congestion"]
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(features)
    return scaled_features, target.values, scaler

def create_lstm_sequences(data, target, seq_length=5):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(target[i + seq_length])
    return np.array(X), np.array(y)

# Train LSTM Model
def train_lstm_model(X, y):
    try:
        model = Sequential([
            LSTM(50, activation="relu", input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
            LSTM(50, activation="relu"),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X, y, epochs=10, batch_size=32, verbose=1)
        return model
    except Exception as e:
        print(f"Error training LSTM model: {e}")
        return None

# Predict Congestion
def predict_congestion(model, scaler, recent_data, seq_length=5):
    if model is None:
        return 0.0
    scaled_data = scaler.transform(recent_data[-seq_length:])
    X = np.array([scaled_data])
    pred = model.predict(X, verbose=0)[0][0]
    return max(pred, 0)  # Ensure non-negative prediction

# Signal Timing Optimization
def optimize_signal_timing(congestion):
    if congestion > 3.0:
        return {"green": 60, "red": 20}
    elif congestion > 1.5:
        return {"green": 45, "red": 25}
    else:
        return {"green": 30, "red": 30}

# Incident Detection
def detect_incidents(df):
    mean_congestion = df["congestion"].mean()
    std_congestion = df["congestion"].std()
    anomalies = df[df["congestion"] > mean_congestion + 2 * std_congestion]
    return [{"time": str(row["timestamp"]), "message": "Sudden congestion spike"} for _, row in anomalies.iterrows()]

# Visualization Functions
def plot_traffic_volume(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["vehicles"], mode="lines+markers", name="Vehicles"))
    fig.update_layout(title="Traffic Volume", xaxis_title="Time", yaxis_title="Vehicles")
    return fig

def generate_heatmap(df):
    m = folium.Map(location=[12.9716, 77.5946], zoom_start=12)
    heat_data = [[row["lat"], row["lon"], row["congestion"]] for _, row in df.iterrows()]
    HeatMap(heat_data).add_to(m)
    return m

# Global Data Store
traffic_data = collect_traffic_data()
processed_features, target, scaler = preprocess_data(traffic_data)
X, y = create_lstm_sequences(processed_features, target)
lstm_model = train_lstm_model(X, y)

# Dash App
app = Dash(__name__)

app.layout = html.Div([
    html.H1("Smart Traffic Dashboard", style={"textAlign": "center", "color": "#333"}),
    html.Div([
        html.Div([
            html.H2("Live Traffic Heatmap"),
            html.Iframe(id="heatmap", width="100%", height="400")
        ], style={"flex": "2", "padding": "10px", "background": "white", "borderRadius": "10px"}),
        html.Div([
            html.H2("Traffic Volume"),
            dcc.Graph(id="volume-graph")
        ], style={"flex": "1", "padding": "10px", "background": "white", "borderRadius": "10px"})
    ], style={"display": "flex", "gap": "20px", "marginBottom": "20px"}),
    html.Div([
        html.Div([
            html.H2("Optimized Signal Timing"),
            html.P(id="signal-timing")
        ], style={"flex": "1", "padding": "10px", "background": "white", "borderRadius": "10px"}),
        html.Div([
            html.H2("Incidents"),
            html.Ul(id="incidents-list")
        ], style={"flex": "1", "padding": "10px", "background": "white", "borderRadius": "10px"}),
        html.Div([
            html.H2("Congestion Prediction"),
            html.P(id="congestion-pred")
        ], style={"flex": "1", "padding": "10px", "background": "white", "borderRadius": "10px"})
    ], style={"display": "flex", "gap": "20px"}),
    dcc.Interval(id="interval-component", interval=10*1000, n_intervals=0)
], style={"padding": "20px", "background": "#f4f4f4"})

@app.callback(
    [Output("heatmap", "srcDoc"),
     Output("volume-graph", "figure"),
     Output("signal-timing", "children"),
     Output("incidents-list", "children"),
     Output("congestion-pred", "children")],
    [Input("interval-component", "n_intervals")]
)
def update_dashboard(n):
    global traffic_data, processed_features, scaler
    traffic_data = collect_traffic_data()
    processed_features, target, _ = preprocess_data(traffic_data)
    
    recent_data = traffic_data[["vehicles", "speed", "hour", "weather_clear", "weather_rain", "weather_fog"]]
    congestion_pred = predict_congestion(lstm_model, scaler, recent_data)
    
    heatmap = generate_heatmap(traffic_data)
    volume_fig = plot_traffic_volume(traffic_data)
    signal_timing = optimize_signal_timing(congestion_pred)
    incidents = detect_incidents(traffic_data)
    
    return (
        heatmap._repr_html_(),
        volume_fig,
        f"Green: {signal_timing['green']}s | Red: {signal_timing['red']}s",
        [html.Li(f"{i['time']}: {i['message']}") for i in incidents],
        f"Predicted Congestion: {congestion_pred:.2f}"
    )

# Real-Time Updates
def update_data_periodically():
    while True:
        time.sleep(10)
        global traffic_data, processed_features
        traffic_data = collect_traffic_data()
        processed_features, _, _ = preprocess_data(traffic_data)

if __name__ == "__main__":
    threading.Thread(target=update_data_periodically, daemon=True).start()
    app.run_server(debug=True, host="0.0.0.0", port=8050)