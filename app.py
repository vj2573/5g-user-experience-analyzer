import streamlit as st
import pandas as pd
from joblib import load
import pickle

# ------------------------------
# Load trained model and LabelEncoder
# ------------------------------
model = load("model/random_forest_5g.joblib")

with open("model/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# ------------------------------
# Streamlit UI
# ------------------------------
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

# ------------------------------
# Mapping function: numeric prediction → Poor / Average / Good
# ------------------------------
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

# ------------------------------
# Predict button
# ------------------------------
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
        'Ping to Google (ms)': ping_google
    }])

    # Predict numeric label
    prediction = model.predict(input_df)[0]

    # Optional: decode original label if needed
    original_label = le.inverse_transform([prediction])[0]

    # Map to Poor / Average / Good
    user_experience = map_quality(prediction)

    st.success(f"Predicted User Experience: {user_experience}")
    st.info(f"(Original label from dataset: {original_label})")