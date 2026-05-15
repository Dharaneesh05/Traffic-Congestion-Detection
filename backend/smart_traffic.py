import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
import folium
from folium.plugins import HeatMap
from flask import Flask, jsonify, render_template_string
import random
import threading
import time

# Simulated Data Collection
def collect_traffic_data():
    # Simulate traffic data (vehicles per hour, speed, congestion level) for 24 hours
    data = {
        "timestamp": pd.date_range(start="2025-04-10 00:00", periods=24, freq="H"),
        "vehicles": [random.randint(50, 500) for _ in range(24)],
        "speed": [random.uniform(10, 60) for _ in range(24)],
        "weather": [random.choice(["clear", "rain", "fog"]) for _ in range(24)],
        "incidents": [random.choice([0, 1]) for _ in range(24)]  # 0 = no incident, 1 = incident
    }
    return pd.DataFrame(data)

# Data Preprocessing
def preprocess_data(df):
    df["hour"] = df["timestamp"].dt.hour
    df["congestion"] = df["vehicles"] / df["speed"]  # Simplified congestion metric
    df["weather_clear"] = (df["weather"] == "clear").astype(int)
    df["weather_rain"] = (df["weather"] == "rain").astype(int)
    df["weather_fog"] = (df["weather"] == "fog").astype(int)
    return df.drop(columns=["timestamp", "weather"])

# Traffic Congestion Prediction
def train_congestion_model(df):
    X = df[["vehicles", "speed", "hour", "weather_clear", "weather_rain", "weather_fog"]]
    y = df["congestion"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def predict_congestion(model, new_data):
    return model.predict(new_data)

# Signal Timing Optimization (Simplified Rule-Based)
def optimize_signal_timing(congestion):
    if congestion > 2.0:
        return {"green": 50, "red": 20}  # Heavy traffic
    elif congestion > 1.0:
        return {"green": 40, "red": 25}  # Moderate traffic
    else:
        return {"green": 30, "red": 30}  # Light traffic

# Incident Detection
def detect_incidents(df):
    incidents = df[df["incidents"] == 1]["timestamp"].tolist()
    return [{"time": str(t), "message": "Accident detected"} for t in incidents]

# Visualization: Traffic Volume Graph
def plot_traffic_volume(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["vehicles"], mode="lines+markers", name="Vehicles"))
    fig.update_layout(title="Traffic Volume (Next 24 Hours)", xaxis_title="Time", yaxis_title="Vehicles")
    return fig.to_html(full_html=False)

# Visualization: Traffic Heatmap
def generate_heatmap(df):
    # Simulated coordinates for a city (e.g., Bengaluru)
    base_lat, base_lon = 12.9716, 77.5946
    heat_data = [[base_lat + random.uniform(-0.05, 0.05), 
                  base_lon + random.uniform(-0.05, 0.05), 
                  row["congestion"]] for _, row in df.iterrows()]
    
    m = folium.Map(location=[base_lat, base_lon], zoom_start=12)
    HeatMap(heat_data).add_to(m)
    return m._repr_html_()

# Flask App for Dashboard
app = Flask(__name__)

# Simulated Real-Time Data
traffic_data = collect_traffic_data()
processed_data = preprocess_data(traffic_data)
model = train_congestion_model(processed_data)

@app.route("/")
def dashboard():
    # Update data for demonstration
    global traffic_data, processed_data
    traffic_data = collect_traffic_data()
    processed_data = preprocess_data(traffic_data)
    
    # Predictions
    latest_data = processed_data.tail(1)[["vehicles", "speed", "hour", "weather_clear", "weather_rain", "weather_fog"]]
    congestion_pred = predict_congestion(model, latest_data)[0]
    signal_timing = optimize_signal_timing(congestion_pred)
    incidents = detect_incidents(traffic_data)
    
    # Visualizations
    volume_graph = plot_traffic_volume(traffic_data)
    heatmap = generate_heatmap(processed_data)
    
    # HTML Template
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Smart Traffic Dashboard</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background: #f4f4f4; }}
            .container {{ display: flex; flex-direction: column; gap: 20px; }}
            .section {{ background: white; padding: 15px; border-radius: 10px; }}
            h2 {{ color: #333; }}
            .heatmap {{ height: 400px; }}
            .graph {{ height: 300px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="section">
                <h2>Live Traffic Heatmap</h2>
                <div class="heatmap">{heatmap}</div>
            </div>
            <div class="section">
                <h2>Traffic Volume (Next 24 Hours)</h2>
                <div class="graph">{volume_graph}</div>
            </div>
            <div class="section">
                <h2>Optimized Signal Timing</h2>
                <p>Green: {signal_timing['green']}s | Red: {signal_timing['red']}s</p>
            </div>
            <div class="section">
                <h2>Incidents</h2>
                <ul>{''.join([f'<li>{i["time"]}: {i["message"]}</li>' for i in incidents])}</ul>
            </div>
            <div class="section">
                <h2>Current Congestion Prediction</h2>
                <p>{congestion_pred:.2f} (Higher = More Congested)</p>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(html)

# Simulate Real-Time Updates
def update_data_periodically():
    while True:
        time.sleep(10)  # Update every 10 seconds
        global traffic_data, processed_data
        traffic_data = collect_traffic_data()
        processed_data = preprocess_data(traffic_data)

if __name__ == "__main__":
    # Start data update thread
    threading.Thread(target=update_data_periodically, daemon=True).start()
    # Run Flask app
    app.run(debug=True, host="0.0.0.0", port=5000)