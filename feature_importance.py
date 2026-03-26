import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

X = pd.read_csv("X.csv")
y = pd.read_csv("y.csv")

model = RandomForestRegressor()
model.fit(X,y.values.ravel())

importance = model.feature_importances_

plt.bar(X.columns, importance)
plt.xticks(rotation=45)
plt.title("Feature Importance for Rainfall Prediction")
plt.show()