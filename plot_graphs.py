# ==============================
# FILE: plot_graphs.py
# PURPOSE: Generate + display graphs
# ==============================

import pandas as pd
import matplotlib.pyplot as plt

# Load data
y = pd.read_csv("y.csv")

if 'tp' in y.columns:
    y = y['tp']
else:
    y = y.iloc[:, 0]

# -----------------------------
# 1. Rainfall Distribution
# -----------------------------
plt.figure()
plt.hist(y, bins=30)
plt.title("Rainfall Distribution")
plt.xlabel("Rainfall (mm)")
plt.ylabel("Frequency")
plt.savefig("rainfall_distribution.png")
plt.show()

# -----------------------------
# 2. Flood Risk Bar Chart
# -----------------------------
def classify(rain):
    if rain < 0.2:
        return "Low"
    elif rain < 1.0:
        return "Moderate"
    else:
        return "High Flood Risk"

labels = y.apply(classify)

plt.figure()
labels.value_counts().plot(kind='bar')
plt.title("Flood Risk Levels")
plt.xlabel("Category")
plt.ylabel("Count")
plt.savefig("flood_risk_bar.png")
plt.show()

# -----------------------------
# 3. Rainfall Trend
# -----------------------------
plt.figure()
plt.plot(y.values[:100])
plt.axhline(y=1.0, linestyle='--')
plt.title("Rainfall Trend with Flood Threshold")
plt.xlabel("Time")
plt.ylabel("Rainfall")
plt.savefig("november_flood_trend.png")
plt.show()

print("✅ Graphs saved AND displayed successfully!")