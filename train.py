import pandas as pd
from joblib import dump
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# -----------------------------
# Data Loading
# -----------------------------
try:
    data = pd.read_csv('5g_network_data.csv')

    # Clean column names
    data.columns = data.columns.str.strip()

    # Fix temperature column if encoding issue
    new_columns = {}
    for col in data.columns:
        if 'Temperature' in col and '°C' not in col:
            new_columns[col] = "Temperature (°C)"

    if new_columns:
        data.rename(columns=new_columns, inplace=True)

    print("Data loaded successfully")
    print(data.columns.tolist())

except Exception as e:
    print(f"Error loading data: {e}")

# -----------------------------
# Data Cleaning
# -----------------------------
try:
    data['Timestamp'] = pd.to_datetime(data['Timestamp'], errors='coerce')
except Exception as e:
    print(f"Timestamp error: {e}")

# Missing values
print("Missing values:")
print(data.isnull().sum())

# Drop important missing rows
data.dropna(subset=['Timestamp', 'Download Speed (Mbps)'], inplace=True)

# Numeric columns
numeric_cols = [
    'Signal Strength (dBm)',
    'Download Speed (Mbps)',
    'Upload Speed (Mbps)',
    'Latency (ms)',
    'Jitter (ms)',
    'Battery Level (%)',
    'Temperature (°C)',
    'Connected Duration (min)',
    'Handover Count',
    'Data Usage (MB)',
    'Video Streaming Quality',
    'Ping to Google (ms)'
]

for col in numeric_cols:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    else:
        print(f"Warning: {col} not found")

data.info()

# -----------------------------
# Exploratory Data Analysis
# -----------------------------
print("Summary Statistics:")
print(data.describe())

# Histograms
plt.figure(figsize=(12,8))

for i, col in enumerate(numeric_cols):
    if col in data.columns:
        plt.subplot(3,4,i+1)
        sns.histplot(data[col].dropna(), kde=True)
        plt.title(col)

plt.tight_layout()
plt.show()

# Correlation heatmap
numeric_df = data.select_dtypes(include=[np.number])

if numeric_df.shape[1] >= 4:
    plt.figure(figsize=(10,8))
    corr = numeric_df.corr()

    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")

    plt.title("Correlation Heatmap")
    plt.show()

# Pairplot
cols_for_pairplot = [col for col in numeric_cols if col in data.columns]

if len(cols_for_pairplot) >= 2:
    sns.pairplot(data[cols_for_pairplot].dropna())
    plt.show()

# Network type distribution
plt.figure(figsize=(8,4))
sns.countplot(x='Network Type', data=data)
plt.title("Network Type Distribution")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# Model Training
# -----------------------------
le = LabelEncoder()

data['Video Streaming Quality'] = le.fit_transform(
    data['Video Streaming Quality']
)

features = [
    'Signal Strength (dBm)',
    'Download Speed (Mbps)',
    'Upload Speed (Mbps)',
    'Latency (ms)',
    'Jitter (ms)',
    'Battery Level (%)',
    'Temperature (°C)',
    'Connected Duration (min)',
    'Handover Count',
    'Data Usage (MB)',
    'Ping to Google (ms)'
]

X = data[features]
y = data['Video Streaming Quality']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Model
# -----------------------------
# Save the LabelEncoder for decoding predictions
os.makedirs("model", exist_ok=True)
with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# Save the trained Random Forest model
dump(model, "model/random_forest_5g.joblib")
print("Model and LabelEncoder saved in 'model/' folder")