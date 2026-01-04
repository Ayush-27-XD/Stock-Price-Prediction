# 📈 Stock Price Prediction using Multiple Models

This project focuses on **stock price prediction** using multiple **time-series and machine learning models**, leveraging **historical stock market data** fetched from Yahoo Finance.

The goal is to compare traditional statistical models with modern deep learning and transformer-based approaches for **next-day stock price prediction**.

---

## 🚀 Models Implemented

The project includes the following models:

### 🔹 Deep Learning Models
- **LSTM (Long Short-Term Memory)**  
  Uses all historical closing prices with sequence-based learning.
- **PatchTST (Transformer-based Time Series Model)**  
  A modern transformer architecture trained on log-returns using patch-based inputs.

### 🔹 Machine Learning Model
- **XGBoost Regressor**  
  Predicts next-day log returns using lag-based feature engineering.

### 🔹 Statistical Models
- **ARIMA**
- **SARIMA (Seasonal ARIMA)**  
  Captures trend and seasonality using log-return transformation.

---

## 📊 Data Source

- **Yahoo Finance (`yfinance`)**
- Uses **maximum available historical data**
- Prices are transformed into **log returns** where stationarity is required

---

## 🧠 Key Features

- Automatic stock data download
- Log-return transformation for stationarity
- Time-based train/test split
- RMSE-based evaluation
- Next-day price prediction
- Visualization of historical prices with predicted value
- Supports **any stock symbol** (e.g., AAPL, MSFT, TSLA)

---

## 🛠️ Technologies Used

- **Python**
- **NumPy, Pandas**
- **Matplotlib**
- **scikit-learn**
- **TensorFlow / Keras**
- **PyTorch**
- **XGBoost**
- **statsmodels**
- **Yahoo Finance API**

---

## 📂 Project Structure

```text
├── ARIMA.py
├── SARIMA.py
├── LSTM.py
├── TRANSFORMER.py   # PatchTST
├── XBOOST.py
├── requirements.txt
├── .gitignore
└── README.md
