import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# -------------------------------
# 1. Fetch data
# -------------------------------
symbol = input("Enter stock symbol (e.g., AAPL): ")
data = yf.download(symbol, period="max", auto_adjust=True)
data.reset_index(inplace=True)

# Keep only Date & Adjusted Close
df = data[['Date', 'Close']].copy()
df.rename(columns={'Close': 'Adj_Close'}, inplace=True)

print(f"Data from {df['Date'].min().date()} to {df['Date'].max().date()}")

# -------------------------------
# 2. Convert price → log returns
# -------------------------------
df['log_return'] = np.log(df['Adj_Close'] / df['Adj_Close'].shift(1))
df.dropna(inplace=True)

# -------------------------------
# 3. Lag feature engineering
# -------------------------------
LAGS = 20
for lag in range(1, LAGS + 1):
    df[f'lag_{lag}'] = df['log_return'].shift(lag)

df.dropna(inplace=True)

X = df[[f'lag_{i}' for i in range(1, LAGS + 1)]]
y = df['log_return']

# -------------------------------
# 4. Time-based train/test split
# -------------------------------
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -------------------------------
# 5. Train XGBoost
# -------------------------------
model = XGBRegressor(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)

print("Training XGBoost...")
model.fit(X_train, y_train)

# -------------------------------
# 6. Evaluation
# -------------------------------
pred_test = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred_test))
print(f"Test RMSE (log-return): {rmse:.6f}")

# -------------------------------
# 7. Predict NEXT DAY price
# -------------------------------
last_features = X.iloc[-1].values.reshape(1, -1)
predicted_log_return = model.predict(last_features)[0]

last_price = float(df['Adj_Close'].iloc[-1])
next_price = last_price * np.exp(predicted_log_return)

next_date = df['Date'].iloc[-1] + pd.Timedelta(days=1)

print(f"\nPredicted Closing Price for {symbol} on {next_date.date()}: ${next_price:.2f}")


# -------------------------------
# 8. Visualization
# -------------------------------
plt.figure(figsize=(12,6))
plt.plot(df['Date'][-200:], df['Adj_Close'][-200:], label="Historical Price")
plt.scatter(next_date, next_price, color='red', label="Predicted Next Day")
plt.title(f"{symbol} Stock Price Prediction (XGBoost - Fixed)")
plt.xlabel("Date")
plt.ylabel("Adjusted Close Price")
plt.legend()
plt.show()
