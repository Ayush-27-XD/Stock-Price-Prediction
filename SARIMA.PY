import yfinance as yf
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
from math import sqrt
import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# USER INPUT
# -----------------------------
symbol = input("Enter stock symbol (e.g., AAPL): ")

# -----------------------------
# LOAD DATA
# -----------------------------
df = yf.download(symbol)

# Handle MultiIndex columns (new yfinance behavior)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Choose correct price column
if 'Adj Close' in df.columns:
    price_col = 'Adj Close'
elif 'Close' in df.columns:
    price_col = 'Close'
else:
    raise ValueError("No usable price column found in Yahoo data")

df = df[[price_col]]
df.rename(columns={price_col: 'price'}, inplace=True)
df.dropna(inplace=True)

print(f"Data from {df.index[0].date()} to {df.index[-1].date()}")

# -----------------------------
# LOG RETURNS
# -----------------------------
df['log_return'] = np.log(df['price'] / df['price'].shift(1))
df.dropna(inplace=True)

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------
train_size = int(len(df) * 0.8)
train, test = df['log_return'][:train_size], df['log_return'][train_size:]

# -----------------------------
# SARIMA MODEL
# Seasonal length = 252 trading days (~1 year)
# -----------------------------
print("Training SARIMA...")
model = SARIMAX(
    train,
    order=(5, 0, 2),
    seasonal_order=(1, 0, 1, 252),
    enforce_stationarity=False,
    enforce_invertibility=False
)

model_fit = model.fit(disp=False)

# -----------------------------
# EVALUATION
# -----------------------------
preds = model_fit.forecast(steps=len(test))
rmse = sqrt(mean_squared_error(test, preds))
print(f"Test RMSE (log-return): {rmse:.6f}")

# -----------------------------
# NEXT DAY PREDICTION
# -----------------------------
next_log_return = model_fit.forecast(steps=1).iloc[0]

last_price = float(df['price'].iloc[-1])
next_price = last_price * np.exp(next_log_return)

next_date = df.index[-1] + pd.tseries.offsets.BDay(1)

print(f"\nPredicted Closing Price for {symbol} on {next_date.date()}: ${next_price:.2f}")
