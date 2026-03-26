import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

X = pd.read_csv("X.csv")
y = pd.read_csv("y.csv")

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestRegressor()
model.fit(X_train,y_train.values.ravel())

pred = model.predict(X_test)

print("Random Forest MAE:", mean_absolute_error(y_test,pred))
# aditya
