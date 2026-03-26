import pandas as pd
import matplotlib.pyplot as plt
import torch

# load test predictions saved from train_model
data = pd.read_csv("y.csv")

plt.figure(figsize=(10,5))
plt.plot(data.values[:200], label="Actual Rainfall")
plt.title("Observed Rainfall Pattern")
plt.xlabel("Days")
plt.ylabel("Rainfall")
plt.legend()
plt.show()