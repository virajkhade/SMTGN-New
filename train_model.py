import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("Loading dataset...")

# -----------------------------
# LOAD DATA
# -----------------------------
X = pd.read_csv("X.csv")
y = pd.read_csv("y.csv")

if 'tp' in y.columns:
    y = y['tp']
else:
    y = y.iloc[:, 0]

# -----------------------------
# LABEL CREATION (BALANCED)
# -----------------------------
def create_labels(rain):
    if rain < 0.2:
        return 0
    elif rain < 1.0:
        return 1
    else:
        return 2

y_class = y.apply(create_labels)

print("\nClass Distribution:")
print(y_class.value_counts())

# -----------------------------
# SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.long)
y_test = torch.tensor(y_test.values, dtype=torch.long)

# -----------------------------
# CLASS WEIGHTS
# -----------------------------
class_counts = np.bincount(y_train.numpy())
class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float32)

# -----------------------------
# MODEL
# -----------------------------
class RainfallModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

model = RainfallModel(X_train.shape[1])

# -----------------------------
# TRAINING
# -----------------------------
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 25

for epoch in range(epochs):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# -----------------------------
# EVALUATION
# -----------------------------
with torch.no_grad():
    outputs = model(X_test)
    _, pred = torch.max(outputs, 1)

print("\nAccuracy:", accuracy_score(y_test, pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred))
print("\nReport:\n", classification_report(y_test, pred, zero_division=0))

# -----------------------------
# SAVE MODEL
# -----------------------------
torch.save(model.state_dict(), "model.pth")
print("✅ Model saved as model.pth")