import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# 1. Load Data
# -------------------------------
X = pd.read_csv("X.csv")
y = pd.read_csv("y.csv")

X = X.values
y = y.values.ravel()

# -------------------------------
# 2. Convert to 3 Classes (FIX ERROR)
# -------------------------------
y = np.where(y < 0.8, 0, y)
y = np.where((y >= 0.8) & (y < 2.5), 1, y)
y = np.where(y >= 2.5, 2, y)

print("Unique classes:", np.unique(y))

# -------------------------------
# 3. Normalize Data
# -------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -------------------------------
# 4. Create Sequences
# -------------------------------
def create_sequences(X, y, seq_length=12):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length):
        X_seq.append(X[i:i+seq_length])
        y_seq.append(y[i+seq_length])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X, y)

# -------------------------------
# 5. Train-Test Split (NO SHUFFLE)
# -------------------------------
split = int(0.8 * len(X_seq))

X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# -------------------------------
# 6. LSTM Model
# -------------------------------
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

# -------------------------------
# 7. Initialize Model
# -------------------------------
input_size = X_train.shape[2]
hidden_size = 128
num_classes = 3

model = LSTMModel(input_size, hidden_size, num_classes)

# -------------------------------
# 8. Loss & Optimizer
# -------------------------------
weights = torch.tensor([1.0, 2.5, 3.0])
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -------------------------------
# 9. Training
# -------------------------------
epochs = 100

for epoch in range(epochs):
    model.train()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# -------------------------------
# 10. Evaluation
# -------------------------------
model.eval()

with torch.no_grad():
    predictions = model(X_test)
    predicted = torch.argmax(predictions, dim=1)

y_pred = predicted.numpy()
y_true = y_test.numpy()

# -------------------------------
# 11. Metrics
# -------------------------------
accuracy = accuracy_score(y_true, y_pred)
print("\nAccuracy:", accuracy)

print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))

print("\nClassification Report:\n", classification_report(y_true, y_pred))

# -------------------------------
# 12. Save Model
# -------------------------------
torch.save(model.state_dict(), "lstm_model.pth")
print("\n✅ Model saved as lstm_model.pth")