import streamlit as st
import pandas as pd
from joblib import load
import pickle


from joblib import load

saved = load("model/5g_federated_slice_analyzer.pkl")

model = saved["model"]
scaler = saved["scaler"]
le = saved["label_encoder"]
features = saved["features"]


st.title("AI-Powered 5G User Experience Analyzer")
st.sidebar.header("Input Network Parameters")

# User input sliders
signal_strength = st.sidebar.slider("Signal Strength (dBm)", -120, 0, -70)
download_speed = st.sidebar.slider("Download Speed (Mbps)", 0, 1000, 100)
upload_speed = st.sidebar.slider("Upload Speed (Mbps)", 0, 1000, 50)
latency = st.sidebar.slider("Latency (ms)", 0, 500, 50)
jitter = st.sidebar.slider("Jitter (ms)", 0, 100, 5)
battery = st.sidebar.slider("Battery Level (%)", 0, 100, 80)
temperature = st.sidebar.slider("Temperature (°C)", 0, 100, 30)
connected_duration = st.sidebar.slider("Connected Duration (min)", 0, 500, 30)
handover_count = st.sidebar.slider("Handover Count", 0, 50, 2)
data_usage = st.sidebar.slider("Data Usage (MB)", 0, 5000, 100)
ping_google = st.sidebar.slider("Ping to Google (ms)", 0, 500, 30)


def map_quality(label):
    """
    Maps numeric prediction to Poor / Average / Good
    Adjust these ranges according to your training labels
    """
    if label in [0, 1, 2]:
        return "Poor"
    elif label == 3:
        return "Average"
    elif label in [4, 5]:
        return "Good"
    else:
        return "Unknown"


if st.button("Predict User Experience"):
    # Make DataFrame with correct feature names
    input_df = pd.DataFrame([{
    'Signal Strength (dBm)': signal_strength,
    'Download Speed (Mbps)': download_speed,
    'Upload Speed (Mbps)': upload_speed,
    'Latency (ms)': latency,
    'Jitter (ms)': jitter,
    'Battery Level (%)': battery,
    'Temperature (°C)': temperature,
    'Connected Duration (min)': connected_duration,
    'Handover Count': handover_count,
    'Data Usage (MB)': data_usage,
    'Ping to Google (ms)': ping_google,
    'Dropped Connection': 0,
    'download_latency_ratio': download_speed / (latency + 1)
}])

    # Predict numeric label
    input_scaled = scaler.transform(input_df[features])
    prediction = model.predict(input_scaled)[0]

   
    original_label = le.inverse_transform([prediction])[0]

    st.success(f"Predicted Slice State: {original_label}")