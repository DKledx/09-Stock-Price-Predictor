# 📈 Stock Price Predictor

## 🎯 Mục Tiêu Dự Án

Dự án **Stock Price Predictor** sẽ dạy bạn xây dựng hệ thống dự báo giá cổ phiếu sử dụng time series analysis và deep learning. Bạn sẽ học từ các kỹ thuật cơ bản như ARIMA đến các mô hình deep learning như LSTM và Prophet. Đây là dự án thực tế với ứng dụng cao trong financial analytics.

## 🎓 Kiến Thức Sẽ Học Được

### 📚 Time Series Analysis
- **Time Series Fundamentals**: Cơ bản về chuỗi thời gian
- **Stationarity**: Tính dừng
- **Trend & Seasonality**: Xu hướng và tính mùa vụ
- **Autocorrelation**: Tự tương quan
- **ARIMA Models**: AutoRegressive Integrated Moving Average

### 🔧 Machine Learning Techniques
- **LSTM**: Long Short-Term Memory
- **GRU**: Gated Recurrent Unit
- **CNN-LSTM**: Convolutional LSTM
- **Attention Mechanisms**: Cơ chế chú ý
- **Ensemble Methods**: Phương pháp kết hợp

### 📊 Financial Analytics
- **Technical Indicators**: Chỉ báo kỹ thuật
- **Risk Metrics**: Các chỉ số rủi ro
- **Portfolio Optimization**: Tối ưu danh mục
- **Backtesting**: Kiểm tra ngược
- **Performance Metrics**: Đánh giá hiệu suất

### 🚀 Advanced Techniques
- **Prophet**: Facebook's forecasting tool
- **Transformer Models**: Mô hình transformer
- **Multi-variate Time Series**: Chuỗi thời gian đa biến
- **Real-time Prediction**: Dự báo thời gian thực

## 📁 Cấu Trúc Dự Án

```
09-Stock-Price-Predictor/
├── README.md
├── notebooks/
│   ├── 01-data-collection.ipynb
│   ├── 02-time-series-analysis.ipynb
│   ├── 03-technical-indicators.ipynb
│   ├── 04-traditional-models.ipynb
│   ├── 05-lstm-models.ipynb
│   ├── 06-prophet-models.ipynb
│   ├── 07-ensemble-methods.ipynb
│   └── 08-backtesting.ipynb
├── src/
│   ├── data_collection.py
│   ├── technical_indicators.py
│   ├── time_series_models.py
│   ├── deep_learning_models.py
│   ├── evaluation.py
│   └── visualization.py
├── data/
│   ├── raw/
│   │   ├── stock_prices/
│   │   └── market_data/
│   └── processed/
├── models/
│   ├── traditional_models/
│   ├── deep_learning_models/
│   └── ensemble_models/
├── reports/
│   ├── backtesting_results/
│   └── performance_analysis/
├── requirements.txt
└── .gitignore
```

## 📊 Dataset Overview

### 📈 Stock Price Data
- **Nguồn**: Yahoo Finance (yfinance), Alpha Vantage
- **Symbols**: AAPL, GOOGL, MSFT, TSLA, AMZN
- **Timeframe**: Daily, Hourly, Intraday
- **Features**: OHLCV (Open, High, Low, Close, Volume)
- **Period**: 5+ years historical data

### 📊 Market Data
- **Nguồn**: FRED, Yahoo Finance
- **Features**: VIX, S&P 500, Interest rates
- **Economic Indicators**: GDP, Inflation, Unemployment
- **Sector Data**: Technology, Healthcare, Finance

### 🔍 Key Features
- **Price Data**: Open, High, Low, Close
- **Volume**: Trading volume
- **Technical Indicators**: RSI, MACD, Bollinger Bands
- **Market Sentiment**: VIX, News sentiment
- **Economic Data**: Interest rates, GDP

## 🚀 Cách Bắt Đầu

### 1. Cài Đặt Môi Trường
```bash
# Tạo virtual environment
python -m venv stock_env
source stock_env/bin/activate  # Linux/Mac
# hoặc
stock_env\Scripts\activate     # Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

### 2. API Keys Setup
```bash
# Alpha Vantage API key (optional)
export ALPHA_VANTAGE_API_KEY="your_api_key_here"

# News API key (optional)
export NEWS_API_KEY="your_news_api_key_here"
```

### 3. Bắt Đầu với Data Collection
Mở `notebooks/01-data-collection.ipynb` để thu thập dữ liệu!

## 📋 Roadmap Học Tập

### ✅ Phase 1: Data Collection
- [ ] Setup data sources
- [ ] Collect stock price data
- [ ] Collect market indicators
- [ ] Data cleaning và preprocessing
- [ ] Data validation

### ✅ Phase 2: Time Series Analysis
- [ ] Exploratory data analysis
- [ ] Stationarity testing
- [ ] Trend và seasonality analysis
- [ ] Autocorrelation analysis
- [ ] Decomposition

### ✅ Phase 3: Technical Indicators
- [ ] Moving averages
- [ ] RSI (Relative Strength Index)
- [ ] MACD (Moving Average Convergence Divergence)
- [ ] Bollinger Bands
- [ ] Volume indicators

### ✅ Phase 4: Traditional Models
- [ ] ARIMA models
- [ ] SARIMA models
- [ ] GARCH models
- [ ] Vector Autoregression (VAR)
- [ ] Model comparison

### ✅ Phase 5: Deep Learning Models
- [ ] LSTM networks
- [ ] GRU networks
- [ ] CNN-LSTM hybrid
- [ ] Attention mechanisms
- [ ] Multi-variate models

### ✅ Phase 6: Advanced Models
- [ ] Prophet forecasting
- [ ] Transformer models
- [ ] Ensemble methods
- [ ] Real-time prediction
- [ ] Model optimization

### ✅ Phase 7: Backtesting
- [ ] Strategy implementation
- [ ] Performance metrics
- [ ] Risk analysis
- [ ] Portfolio optimization
- [ ] Live trading simulation

## 🔧 Data Collection

### 📈 Stock Price Data
```python
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def collect_stock_data(symbols, period="5y", interval="1d"):
    """Collect stock price data from Yahoo Finance"""
    data = {}
    
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            # Add symbol column
            df['Symbol'] = symbol
            
            # Add technical indicators
            df = add_technical_indicators(df)
            
            data[symbol] = df
            print(f"✅ Collected data for {symbol}: {len(df)} records")
            
        except Exception as e:
            print(f"❌ Error collecting data for {symbol}: {e}")
    
    return data

def add_technical_indicators(df):
    """Add technical indicators to stock data"""
    # Moving averages
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    
    # RSI
    df['RSI'] = calculate_rsi(df['Close'])
    
    # MACD
    df['MACD'], df['MACD_Signal'] = calculate_macd(df['Close'])
    
    # Bollinger Bands
    df['BB_Upper'], df['BB_Lower'] = calculate_bollinger_bands(df['Close'])
    
    return df
```

### 📊 Market Data
```python
def collect_market_data():
    """Collect market-wide data"""
    market_data = {}
    
    # VIX (Volatility Index)
    vix = yf.Ticker("^VIX")
    market_data['VIX'] = vix.history(period="5y")
    
    # S&P 500
    sp500 = yf.Ticker("^GSPC")
    market_data['SP500'] = sp500.history(period="5y")
    
    # Interest rates (10-year Treasury)
    treasury = yf.Ticker("^TNX")
    market_data['Treasury'] = treasury.history(period="5y")
    
    return market_data
```

## 📊 Technical Indicators

### 📈 Moving Averages
```python
def calculate_moving_averages(df, windows=[5, 10, 20, 50, 200]):
    """Calculate moving averages"""
    for window in windows:
        df[f'MA_{window}'] = df['Close'].rolling(window=window).mean()
    
    return df

def calculate_ema(df, windows=[12, 26]):
    """Calculate exponential moving averages"""
    for window in windows:
        df[f'EMA_{window}'] = df['Close'].ewm(span=window).mean()
    
    return df
```

### 📊 RSI (Relative Strength Index)
```python
def calculate_rsi(prices, window=14):
    """Calculate RSI indicator"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi
```

### 📈 MACD
```python
def calculate_macd(prices, fast=12, slow=26, signal=9):
    """Calculate MACD indicator"""
    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()
    
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal).mean()
    macd_histogram = macd - macd_signal
    
    return macd, macd_signal, macd_histogram
```

### 📊 Bollinger Bands
```python
def calculate_bollinger_bands(prices, window=20, num_std=2):
    """Calculate Bollinger Bands"""
    rolling_mean = prices.rolling(window=window).mean()
    rolling_std = prices.rolling(window=window).std()
    
    upper_band = rolling_mean + (rolling_std * num_std)
    lower_band = rolling_mean - (rolling_std * num_std)
    
    return upper_band, lower_band, rolling_mean
```

## 🤖 Traditional Models

### 📊 ARIMA Model
```python
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose

def check_stationarity(timeseries):
    """Check if time series is stationary"""
    result = adfuller(timeseries.dropna())
    print('ADF Statistic:', result[0])
    print('p-value:', result[1])
    print('Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value}')
    
    return result[1] < 0.05

def fit_arima_model(timeseries, order=(1, 1, 1)):
    """Fit ARIMA model"""
    model = ARIMA(timeseries, order=order)
    fitted_model = model.fit()
    
    return fitted_model

def forecast_arima(model, steps=30):
    """Make forecasts with ARIMA model"""
    forecast = model.forecast(steps=steps)
    confidence_intervals = model.get_forecast(steps=steps).conf_int()
    
    return forecast, confidence_intervals
```

### 📈 SARIMA Model
```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

def fit_sarima_model(timeseries, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
    """Fit SARIMA model"""
    model = SARIMAX(timeseries, order=order, seasonal_order=seasonal_order)
    fitted_model = model.fit(disp=False)
    
    return fitted_model
```

## 🧠 Deep Learning Models

### 🔄 LSTM Model
```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def create_lstm_model(input_shape, units=50, dropout=0.2):
    """Create LSTM model for stock price prediction"""
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=input_shape),
        Dropout(dropout),
        LSTM(units, return_sequences=True),
        Dropout(dropout),
        LSTM(units),
        Dropout(dropout),
        Dense(1)
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def prepare_lstm_data(data, sequence_length=60):
    """Prepare data for LSTM model"""
    X, y = [], []
    
    for i in range(sequence_length, len(data)):
        X.append(data[i-sequence_length:i])
        y.append(data[i])
    
    return np.array(X), np.array(y)
```

### 🎯 Multi-variate LSTM
```python
def create_multivariate_lstm(input_shape, units=50, dropout=0.2):
    """Create multi-variate LSTM model"""
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=input_shape),
        Dropout(dropout),
        LSTM(units, return_sequences=True),
        Dropout(dropout),
        LSTM(units),
        Dropout(dropout),
        Dense(25),
        Dense(1)
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model
```

## 🚀 Prophet Model

### 📊 Facebook Prophet
```python
from prophet import Prophet
import pandas as pd

def fit_prophet_model(df, target_column='Close'):
    """Fit Prophet model"""
    # Prepare data for Prophet
    prophet_data = df.reset_index()
    prophet_data = prophet_data[['Date', target_column]]
    prophet_data.columns = ['ds', 'y']
    
    # Create and fit model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05
    )
    
    model.fit(prophet_data)
    
    return model

def forecast_prophet(model, periods=30):
    """Make forecasts with Prophet"""
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    
    return forecast
```

## 📊 Model Evaluation

### 🎯 Time Series Metrics
```python
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def evaluate_time_series_model(y_true, y_pred, model_name):
    """Evaluate time series model"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    print(f"\n=== {model_name} Evaluation ===")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MAPE: {mape:.2f}%")
    
    return {'RMSE': rmse, 'MAE': mae, 'MAPE': mape}
```

### 📈 Visualization
```python
def plot_predictions(y_true, y_pred, model_name, dates=None):
    """Plot actual vs predicted values"""
    plt.figure(figsize=(15, 8))
    
    if dates is not None:
        plt.plot(dates, y_true, label='Actual', alpha=0.7)
        plt.plot(dates, y_pred, label='Predicted', alpha=0.7)
    else:
        plt.plot(y_true, label='Actual', alpha=0.7)
        plt.plot(y_pred, label='Predicted', alpha=0.7)
    
    plt.title(f'{model_name} - Actual vs Predicted')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
```

## 🎯 Backtesting

### 📊 Strategy Implementation
```python
def backtest_strategy(predictions, actual_prices, initial_capital=10000):
    """Backtest trading strategy"""
    capital = initial_capital
    position = 0
    trades = []
    
    for i in range(1, len(predictions)):
        # Simple strategy: buy if predicted price > current price
        if predictions[i] > actual_prices[i-1] and position == 0:
            # Buy
            position = capital / actual_prices[i-1]
            capital = 0
            trades.append(('BUY', actual_prices[i-1], i))
        
        elif predictions[i] < actual_prices[i-1] and position > 0:
            # Sell
            capital = position * actual_prices[i-1]
            position = 0
            trades.append(('SELL', actual_prices[i-1], i))
    
    # Final position
    if position > 0:
        capital = position * actual_prices[-1]
    
    return capital, trades

def calculate_performance_metrics(initial_capital, final_capital, trades):
    """Calculate performance metrics"""
    total_return = (final_capital - initial_capital) / initial_capital * 100
    num_trades = len(trades) // 2  # Buy-sell pairs
    
    print(f"Initial Capital: ${initial_capital:,.2f}")
    print(f"Final Capital: ${final_capital:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Number of Trades: {num_trades}")
    
    return total_return, num_trades
```

## 🎯 Expected Results

Sau khi hoàn thành dự án này, bạn sẽ có:

1. **Functional Prediction System**: Dự báo giá cổ phiếu
2. **Multiple Model Types**: ARIMA, LSTM, Prophet
3. **Technical Analysis**: Chỉ báo kỹ thuật
4. **Backtesting Framework**: Kiểm tra strategy
5. **Real-time Capability**: Dự báo thời gian thực

## 🔍 Key Insights to Discover

### 📊 Market Insights
- **Volatility** ảnh hưởng đến prediction accuracy
- **News events** có impact lớn
- **Technical indicators** hữu ích cho short-term
- **Fundamental analysis** quan trọng cho long-term

### 🎯 Model Insights
- **LSTM** tốt cho pattern recognition
- **Prophet** tốt cho trend và seasonality
- **Ensemble methods** thường cho kết quả tốt hơn
- **Real-time data** cần thiết cho accuracy

## 📚 Tài Liệu Tham Khảo

- [Yahoo Finance API](https://pypi.org/project/yfinance/)
- [Prophet Documentation](https://facebook.github.io/prophet/)
- [Alpha Vantage API](https://www.alphavantage.co/)
- [Technical Analysis Library](https://github.com/bukosabino/ta)

## 🏆 Next Steps

Sau khi hoàn thành Stock Price Predictor, bạn có thể:
- Deploy model lên production
- Chuyển sang dự án 10: Neural Network from Scratch
- Thử cryptocurrency prediction
- Phát triển trading bot

## 🎨 Bonus: Streamlit Dashboard

Tạo web app để demo model:
- Real-time stock data
- Interactive predictions
- Technical indicators
- Backtesting results
- Portfolio performance

---

**Happy Predicting! 📈**

*Hãy bắt đầu với data collection và khám phá thế giới financial analytics!*
