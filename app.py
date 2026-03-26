# ==============================
# FILE: app.py
# PURPOSE: UI + Flood Prediction + Graph Display
# ==============================

import streamlit as st
import torch
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Flood Prediction", layout="centered")

st.title("🌊 Flood Prediction System (November)")
st.subheader("Rainfall → Flood Risk + Visualization")

# -----------------------------
# LOAD DATA
# -----------------------------
X = pd.read_csv("X.csv")

scaler = StandardScaler()
scaler.fit(X)

# -----------------------------
# MODEL
# -----------------------------
class RainfallModel(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_size, 64)
        self.relu = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(64, 32)
        self.fc3 = torch.nn.Linear(32, 3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

model = RainfallModel(X.shape[1])

if os.path.exists("model.pth"):
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
else:
    st.error("Run train_model.py first!")
    st.stop()

# -----------------------------
# MONTH INPUT
# -----------------------------
month = st.selectbox("Select Month", [
    "January","February","March","April","May","June",
    "July","August","September","October","November","December"
])

# -----------------------------
# INPUT FEATURES
# -----------------------------
st.write("### Enter environmental parameters:")

inputs = []
for col in X.columns:
    val = st.number_input(f"{col}", value=float(X[col].mean()))
    inputs.append(val)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Flood Risk"):

    input_array = np.array(inputs).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1).numpy()[0]
        pred = np.argmax(probs)

    st.markdown("---")

    if month == "November":
        if pred == 2:
            st.error("🚨 HIGH FLOOD RISK")
        elif pred == 1:
            st.warning("⚠️ MODERATE FLOOD RISK")
        else:
            st.success("✅ LOW FLOOD RISK")
    else:
        st.info("Flood prediction focused on November")

    # Confidence
    st.write("### 📊 Prediction Confidence")
    st.write(f"Low: {probs[0]*100:.2f}%")
    st.write(f"Moderate: {probs[1]*100:.2f}%")
    st.write(f"Heavy: {probs[2]*100:.2f}%")

# -----------------------------
# SHOW GRAPHS IN UI
# -----------------------------
st.markdown("---")
st.write("## 📊 Data Visualization")

if os.path.exists("rainfall_distribution.png"):
    st.image("rainfall_distribution.png", caption="Rainfall Distribution")

if os.path.exists("flood_risk_bar.png"):
    st.image("flood_risk_bar.png", caption="Flood Risk Levels")

if os.path.exists("november_flood_trend.png"):
    st.image("november_flood_trend.png", caption="Rainfall Trend with Flood Threshold")