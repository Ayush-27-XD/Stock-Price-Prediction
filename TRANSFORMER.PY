import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# -----------------------------
# 1. Data Download
# -----------------------------
symbol = input("Enter stock symbol (e.g., AAPL): ")
data = yf.download(symbol, period="max", auto_adjust=True)

# FIX: Flatten MultiIndex columns
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data.reset_index(inplace=True)

df = data[['Date', 'Close']].rename(columns={'Close': 'Adj_Close'})

print(f"Data from {df['Date'].min().date()} to {df['Date'].max().date()}")

# -----------------------------
# 2. Log Returns (Stationary)
# -----------------------------
df['log_return'] = np.log(df['Adj_Close'] / df['Adj_Close'].shift(1))
df.dropna(inplace=True)

returns = df['log_return'].values

# -----------------------------
# 3. Dataset (Patch Creation)
# -----------------------------
SEQ_LEN = 512
PATCH_LEN = 16
STRIDE = 16

class PatchTSTDataset(Dataset):
    def __init__(self, series):
        self.series = series

    def __len__(self):
        return len(self.series) - SEQ_LEN

    def __getitem__(self, idx):
        seq = self.series[idx:idx + SEQ_LEN]
        target = self.series[idx + SEQ_LEN]

        patches = []
        for i in range(0, SEQ_LEN - PATCH_LEN + 1, STRIDE):
            patches.append(seq[i:i + PATCH_LEN])

        return torch.tensor(patches, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)

dataset = PatchTSTDataset(returns)

train_size = int(len(dataset) * 0.8)
train_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32)

# -----------------------------
# 4. PatchTST Model
# -----------------------------
class PatchTST(nn.Module):
    def __init__(self, patch_len, d_model=64, nhead=4, num_layers=4):
        super().__init__()

        self.patch_embedding = nn.Linear(patch_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.fc(x).squeeze()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PatchTST(PATCH_LEN).to(device)

# -----------------------------
# 5. Training
# -----------------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

EPOCHS = 15

print("Training PatchTST...")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss / len(train_loader):.6f}")

# -----------------------------
# 6. Evaluation
# -----------------------------
model.eval()
preds, actuals = [], []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        pred = model(x).cpu().numpy()
        preds.extend(pred)
        actuals.extend(y.numpy())

rmse = np.sqrt(mean_squared_error(actuals, preds))
print(f"Test RMSE (log-return): {rmse:.6f}")

# -----------------------------
# 7. Next-Day Prediction
# -----------------------------
last_seq = returns[-SEQ_LEN:]

patches = []
for i in range(0, SEQ_LEN - PATCH_LEN + 1, STRIDE):
    patches.append(last_seq[i:i + PATCH_LEN])

x_input = torch.tensor([patches], dtype=torch.float32).to(device)

with torch.no_grad():
    next_log_return = model(x_input).item()

last_price = float(df['Adj_Close'].iloc[-1])
next_price = last_price * np.exp(next_log_return)
next_date = df['Date'].iloc[-1] + pd.Timedelta(days=1)

print(f"\nPredicted Closing Price for {symbol} on {next_date.date()}: ${next_price:.2f}")


# -----------------------------
# 8. Visualization
# -----------------------------
plt.figure(figsize=(12,6))
plt.plot(df['Date'][-200:], df['Adj_Close'][-200:], label="Historical Price")
plt.scatter(next_date, next_price, color='red', label="Predicted Next Day")
plt.title(f"{symbol} Stock Price Prediction (PatchTST)")
plt.xlabel("Date")
plt.ylabel("Adjusted Close Price")
plt.legend()
plt.show()
