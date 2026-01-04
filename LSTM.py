# Stock Price Prediction using LSTM (All historical data for prediction)
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# -------------------------------
# 1. Fetch Stock Data
# -------------------------------
symbol = input("Enter stock symbol (e.g., AAPL): ")
data = yf.download(symbol, start="1900-01-01")  # all historical data
data.reset_index(inplace=True)

print(f"Data fetched: {data.shape[0]} rows")
print(data.head())

# -------------------------------
# 2. Prepare Data
# -------------------------------
prices = data['Close'].values.reshape(-1,1)
scaler = MinMaxScaler(feature_range=(0,1))
scaled_prices = scaler.fit_transform(prices)

# Use sequences for LSTM
seq_length = 60  # minimal sequence length for training
def create_sequences(data, seq_length=60):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_prices, seq_length)
X = X.reshape(X.shape[0], X.shape[1], 1)

# -------------------------------
# 3. Build LSTM Model
# -------------------------------
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)))
model.add(Dropout(0.2))
model.add(LSTM(50))
model.add(Dropout(0.2))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')

# -------------------------------
# 4. Train Model
# -------------------------------
print("Training model...")
model.fit(X, y, epochs=20, batch_size=32)
print("Training completed!")

# -------------------------------
# 5. Predict Next Day Price (All historical data used)
# -------------------------------
# Use all historical data for prediction
full_sequence = scaled_prices[-len(scaled_prices):]  # everything
X_test = []
for i in range(seq_length, len(full_sequence)):
    X_test.append(full_sequence[i-seq_length:i, 0])
X_test = np.array(X_test)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Predict using the last sequence (end of all historical data)
predicted_scaled = model.predict(X_test[-1].reshape(1, seq_length, 1))
predicted_price = scaler.inverse_transform(predicted_scaled)

next_day = data['Date'].iloc[-1] + pd.Timedelta(days=1)
print(f"\nPredicted Closing Price for {symbol} on {next_day.date()}: ${predicted_price[0][0]:.2f}")

# -------------------------------
# 6. Plot Historical + Predicted
# -------------------------------
plt.figure(figsize=(12,6))
plt.plot(data['Date'][-200:], data['Close'][-200:], label='Historical Price')
plt.scatter(next_day, predicted_price[0][0], color='red', label='Predicted Next Day')
plt.title(f"{symbol} Stock Price Prediction (All Historical Data Used)")
plt.xlabel("Date")
plt.ylabel("Close Price USD")
plt.legend()
plt.show()
