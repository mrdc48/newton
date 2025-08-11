import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import io
import base64
from datetime import datetime, timedelta
import threading
import time

class EnhancedForexPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.data = None
        self.predictions = None
        
        # Enhanced currency pairs with proper Yahoo Finance symbols
        self.currency_pairs = {
            '🥇 XAU/USD (Gold)': 'GC=F',
            '🔥 BTC/USD': 'BTC-USD',
            '💎 ETH/USD': 'ETH-USD',
            '🛢️ Crude Oil': 'CL=F',
            '💰 EUR/USD': 'EURUSD=X',
            '💷 GBP/USD': 'GBPUSD=X',
            '💴 USD/JPY': 'USDJPY=X',
            '🇦🇺 AUD/USD': 'AUDUSD=X',
            '🇨🇦 USD/CAD': 'USDCAD=X',
            '🇨🇭 USD/CHF': 'USDCHF=X'
        }
        
        # Lot size configurations for MT5
        self.lot_sizes = {
            'micro': 0.01,    # $0.10 per pip
            'mini': 0.1,      # $1 per pip  
            'standard': 1.0,  # $10 per pip
            'large': 10.0     # $100 per pip
        }
        
        # Risk management settings
        self.risk_settings = {
            'conservative': {'risk_pct': 1, 'reward_ratio': 1.5},
            'moderate': {'risk_pct': 2, 'reward_ratio': 2.0},
            'aggressive': {'risk_pct': 3, 'reward_ratio': 2.5}
        }
        
    def fetch_data(self, symbol, period='6mo', interval='1h'):
        """Enhanced data fetching with better error handling"""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period, interval=interval)
            
            if data.empty:
                # Try alternative approach for forex pairs
                if '=X' in symbol:
                    # Try without =X suffix for some forex pairs
                    alt_symbol = symbol.replace('=X', '')
                    ticker = yf.Ticker(alt_symbol)
                    data = ticker.history(period=period, interval=interval)
            
            if data.empty:
                raise ValueError(f"No data found for {symbol}")
                
            # Calculate enhanced technical indicators
            data = self.calculate_enhanced_indicators(data)
            return data
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None
    
    def calculate_enhanced_indicators(self, data):
        """Calculate comprehensive technical indicators for better predictions"""
        # Basic OHLCV
        data['Typical_Price'] = (data['High'] + data['Low'] + data['Close']) / 3
        
        # Moving Averages (Multiple timeframes)
        for period in [5, 10, 20, 50, 100, 200]:
            data[f'SMA_{period}'] = data['Close'].rolling(window=period).mean()
            data[f'EMA_{period}'] = data['Close'].ewm(span=period).mean()
        
        # MACD with signal
        data['EMA_12'] = data['Close'].ewm(span=12).mean()
        data['EMA_26'] = data['Close'].ewm(span=26).mean()
        data['MACD'] = data['EMA_12'] - data['EMA_26']
        data['MACD_Signal'] = data['MACD'].ewm(span=9).mean()
        data['MACD_Histogram'] = data['MACD'] - data['MACD_Signal']
        
        # RSI (Multiple periods)
        for period in [14, 21]:
            delta = data['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            data[f'RSI_{period}'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        for period in [20, 50]:
            sma = data['Close'].rolling(window=period).mean()
            std = data['Close'].rolling(window=period).std()
            data[f'BB_Upper_{period}'] = sma + (std * 2)
            data[f'BB_Lower_{period}'] = sma - (std * 2)
            data[f'BB_Width_{period}'] = data[f'BB_Upper_{period}'] - data[f'BB_Lower_{period}']
            data[f'BB_Position_{period}'] = (data['Close'] - data[f'BB_Lower_{period}']) / data[f'BB_Width_{period}']
        
        # Stochastic Oscillator
        high_14 = data['High'].rolling(window=14).max()
        low_14 = data['Low'].rolling(window=14).min()
        data['Stoch_K'] = ((data['Close'] - low_14) / (high_14 - low_14)) * 100
        data['Stoch_D'] = data['Stoch_K'].rolling(window=3).mean()
        
        # Average True Range (ATR) - Real implementation
        data['TR1'] = data['High'] - data['Low']
        data['TR2'] = abs(data['High'] - data['Close'].shift(1))
        data['TR3'] = abs(data['Low'] - data['Close'].shift(1))
        data['True_Range'] = data[['TR1', 'TR2', 'TR3']].max(axis=1)
        data['ATR'] = data['True_Range'].rolling(window=14).mean()
        
        # Volume indicators
        data['Volume_SMA'] = data['Volume'].rolling(window=20).mean()
        data['Volume_Ratio'] = data['Volume'] / data['Volume_SMA']
        data['OBV'] = (data['Volume'] * np.where(data['Close'] > data['Close'].shift(1), 1, 
                      np.where(data['Close'] < data['Close'].shift(1), -1, 0))).cumsum()
        
        # Price action patterns
        data['Doji'] = abs(data['Close'] - data['Open']) / (data['High'] - data['Low'])
        data['Upper_Shadow'] = data['High'] - np.maximum(data['Open'], data['Close'])
        data['Lower_Shadow'] = np.minimum(data['Open'], data['Close']) - data['Low']
        data['Body_Size'] = abs(data['Close'] - data['Open'])
        
        # Volatility indicators
        data['Price_Change'] = data['Close'].pct_change()
        data['Volatility'] = data['Price_Change'].rolling(window=20).std() * np.sqrt(252)
        data['High_Low_Pct'] = (data['High'] - data['Low']) / data['Close']
        
        # Support and Resistance levels (simplified)
        data['Resistance'] = data['High'].rolling(window=20).max()
        data['Support'] = data['Low'].rolling(window=20).min()
        data['Price_Position'] = (data['Close'] - data['Support']) / (data['Resistance'] - data['Support'])
        
        return data
    
    def prepare_enhanced_features(self, data):
        """Prepare comprehensive feature set for ML model"""
        features = [
            'Open', 'High', 'Low', 'Close', 'Volume', 'Typical_Price',
            
            # Moving averages
            'SMA_5', 'SMA_10', 'SMA_20', 'SMA_50', 'SMA_100',
            'EMA_5', 'EMA_10', 'EMA_20', 'EMA_50',
            
            # MACD
            'MACD', 'MACD_Signal', 'MACD_Histogram',
            
            # RSI
            'RSI_14', 'RSI_21',
            
            # Bollinger Bands
            'BB_Upper_20', 'BB_Lower_20', 'BB_Width_20', 'BB_Position_20',
            
            # Stochastic
            'Stoch_K', 'Stoch_D',
            
            # ATR and volatility
            'ATR', 'Volatility', 'High_Low_Pct',
            
            # Volume
            'Volume_SMA', 'Volume_Ratio', 'OBV',
            
            # Price patterns
            'Doji', 'Upper_Shadow', 'Lower_Shadow', 'Body_Size',
            
            # Support/Resistance
            'Price_Position',
            
            # Price changes
            'Price_Change'
        ]
        
        # Add lagged features (more periods for better prediction)
        for i in range(1, 10):  # 9 periods back
            data[f'Close_lag_{i}'] = data['Close'].shift(i)
            data[f'Volume_lag_{i}'] = data['Volume'].shift(i)
            data[f'RSI_lag_{i}'] = data['RSI_14'].shift(i)
            features.extend([f'Close_lag_{i}', f'Volume_lag_{i}', f'RSI_lag_{i}'])
        
        # Create multiple future targets for better prediction
        for i in range(1, 6):  # Predict next 5 candles
            data[f'Future_Open_{i}'] = data['Open'].shift(-i)
            data[f'Future_High_{i}'] = data['High'].shift(-i)
            data[f'Future_Low_{i}'] = data['Low'].shift(-i)
            data[f'Future_Close_{i}'] = data['Close'].shift(-i)
        
        return data, features
    
    def train_enhanced_model(self, data, features):
        """Train enhanced ML models with better algorithms"""
        clean_data = data.dropna()
        
        if len(clean_data) < 100:
            raise ValueError("Not enough data for training")
        
        X = clean_data[features]
        
        # Train models for multiple future periods
        self.models = {}
        
        for period in range(1, 6):  # Predict next 5 candles
            targets = [f'Future_Open_{period}', f'Future_High_{period}', 
                      f'Future_Low_{period}', f'Future_Close_{period}']
            
            for target in targets:
                y = clean_data[target]
                
                # Scale features
                X_scaled = self.scaler.fit_transform(X)
                
                # Use Gradient Boosting for better accuracy
                model = GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42
                )
                model.fit(X_scaled, y)
                self.models[target] = model
        
        return clean_data
    
    def predict_multiple_candles(self, data, features, num_candles=5):
        """Predict multiple upcoming candles"""
        if not self.models:
            raise ValueError("Model not trained")
        
        latest_data = data[features].iloc[-1:].values
        latest_scaled = self.scaler.transform(latest_data)
        
        predictions = {}
        current_price = data['Close'].iloc[-1]
        
        for period in range(1, num_candles + 1):
            period_pred = {}
            
            targets = [f'Future_Open_{period}', f'Future_High_{period}', 
                      f'Future_Low_{period}', f'Future_Close_{period}']
            
            for target in targets:
                if target in self.models:
                    pred = self.models[target].predict(latest_scaled)[0]
                    key = target.replace(f'Future_', '').replace(f'_{period}', '')
                    period_pred[key] = pred
            
            predictions[f'candle_{period}'] = period_pred
        
        # Add metadata
        predictions['current_price'] = current_price
        predictions['prediction_time'] = datetime.now()
        
        return predictions
    
    def generate_trading_signals(self, data, predictions, pair_name, account_balance=10000):
        """Generate detailed trading signals with entry, SL, TP, and lot sizing"""
        signals = {}
        current_price = predictions['current_price']
        
        # Get the first predicted candle
        next_candle = predictions['candle_1']
        predicted_close = next_candle['Close']
        predicted_high = next_candle['High']
        predicted_low = next_candle['Low']
        
        # Determine trend direction
        price_change = predicted_close - current_price
        trend = "BULLISH" if price_change > 0 else "BEARISH"
        
        # Calculate ATR for stop loss
        atr = data['ATR'].iloc[-1]
        
        # Generate signals based on trend
        if trend == "BULLISH":
            entry_price = current_price + (atr * 0.1)  # Slight premium for entry
            stop_loss = current_price - (atr * 1.5)    # 1.5 ATR stop loss
            take_profit_1 = current_price + (atr * 2.0) # 2 ATR take profit
            take_profit_2 = current_price + (atr * 3.0) # 3 ATR take profit
            signal_type = "BUY"
        else:
            entry_price = current_price - (atr * 0.1)  # Slight discount for entry
            stop_loss = current_price + (atr * 1.5)    # 1.5 ATR stop loss
            take_profit_1 = current_price - (atr * 2.0) # 2 ATR take profit
            take_profit_2 = current_price - (atr * 3.0) # 3 ATR take profit
            signal_type = "SELL"
        
        # Calculate risk and lot sizing
        risk_pips = abs(entry_price - stop_loss)
        
        # For different risk levels
        for risk_level, settings in self.risk_settings.items():
            risk_amount = account_balance * (settings['risk_pct'] / 100)
            
            # Calculate lot size based on risk (simplified calculation)
            if 'XAU' in pair_name or 'Gold' in pair_name:
                pip_value = 0.1  # Gold pip value
                lot_size = min(risk_amount / (risk_pips * pip_value * 100), 10.0)
            else:
                pip_value = 0.0001  # Standard forex pip
                lot_size = min(risk_amount / (risk_pips * pip_value * 100000), 10.0)
            
            lot_size = max(0.01, round(lot_size, 2))  # Minimum 0.01 lot
            
            # Calculate potential profit
            profit_pips_1 = abs(take_profit_1 - entry_price)
            profit_pips_2 = abs(take_profit_2 - entry_price)
            
            if 'XAU' in pair_name or 'Gold' in pair_name:
                potential_profit_1 = profit_pips_1 * pip_value * lot_size * 100
                potential_profit_2 = profit_pips_2 * pip_value * lot_size * 100
            else:
                potential_profit_1 = profit_pips_1 * pip_value * lot_size * 100000
                potential_profit_2 = profit_pips_2 * pip_value * lot_size * 100000
            
            signals[risk_level] = {
                'signal_type': signal_type,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'take_profit_1': take_profit_1,
                'take_profit_2': take_profit_2,
                'lot_size': lot_size,
                'risk_amount': risk_amount,
                'potential_profit_1': potential_profit_1,
                'potential_profit_2': potential_profit_2,
                'risk_reward_1': potential_profit_1 / risk_amount if risk_amount > 0 else 0,
                'risk_reward_2': potential_profit_2 / risk_amount if risk_amount > 0 else 0,
                'confidence': self.calculate_signal_confidence(data)
            }
        
        # Add market analysis
        signals['market_analysis'] = {
            'trend': trend,
            'atr': atr,
            'volatility': data['Volatility'].iloc[-1],
            'rsi': data['RSI_14'].iloc[-1],
            'bb_position': data['BB_Position_20'].iloc[-1],
            'volume_ratio': data['Volume_Ratio'].iloc[-1]
        }
        
        return signals
    
    def calculate_signal_confidence(self, data):
        """Calculate signal confidence based on technical indicators"""
        rsi = data['RSI_14'].iloc[-1]
        bb_pos = data['BB_Position_20'].iloc[-1]
        volume_ratio = data['Volume_Ratio'].iloc[-1]
        macd_hist = data['MACD_Histogram'].iloc[-1]
        
        confidence = 50  # Base confidence
        
        # RSI confidence
        if 30 < rsi < 70:
            confidence += 10
        elif rsi > 80 or rsi < 20:
            confidence += 5
        
        # Bollinger Bands position
        if 0.2 < bb_pos < 0.8:
            confidence += 10
        
        # Volume confirmation
        if volume_ratio > 1.2:
            confidence += 15
        elif volume_ratio > 1.0:
            confidence += 5
        
        # MACD confirmation
        if abs(macd_hist) > 0:
            confidence += 10
        
        return min(confidence, 95)  # Cap at 95%

class EnhancedForexGUI:
    def __init__(self):
        self.predictor = EnhancedForexPredictor()
        self.root = tk.Tk()
        self.root.title("Enhanced Forex Predictor with XAU/USD & Trading Signals")
        self.root.geometry("1400x900")
        
        self.create_enhanced_widgets()
        self.current_data = None
        
    def create_enhanced_widgets(self):
        # Main frame with notebook for tabs
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Prediction Tab
        pred_frame = ttk.Frame(notebook)
        notebook.add(pred_frame, text="Predictions & Signals")
        
        # Settings Tab
        settings_frame = ttk.Frame(notebook)
        notebook.add(settings_frame, text="Settings")
        
        self.create_prediction_tab(pred_frame)
        self.create_settings_tab(settings_frame)
        
    def create_prediction_tab(self, parent):
        # Control panel
        control_frame = ttk.LabelFrame(parent, text="Trading Controls")
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Currency pair selection
        ttk.Label(control_frame, text="Currency Pair:").grid(row=0, column=0, padx=5, pady=5)
        self.currency_var = tk.StringVar(value='🥇 XAU/USD (Gold)')
        currency_combo = ttk.Combobox(control_frame, textvariable=self.currency_var, 
                                    values=list(self.predictor.currency_pairs.keys()), width=20)
        currency_combo.grid(row=0, column=1, padx=5, pady=5)
        
        # Time period
        ttk.Label(control_frame, text="Period:").grid(row=0, column=2, padx=5, pady=5)
        self.period_var = tk.StringVar(value='3mo')
        period_combo = ttk.Combobox(control_frame, textvariable=self.period_var,
                                  values=['1mo', '3mo', '6mo', '1y', '2y'])
        period_combo.grid(row=0, column=3, padx=5, pady=5)
        
        # Interval
        ttk.Label(control_frame, text="Interval:").grid(row=0, column=4, padx=5, pady=5)
        self.interval_var = tk.StringVar(value='1h')
        interval_combo = ttk.Combobox(control_frame, textvariable=self.interval_var,
                                    values=['15m', '30m', '1h', '4h', '1d'])
        interval_combo.grid(row=0, column=5, padx=5, pady=5)
        
        # Account balance
        ttk.Label(control_frame, text="Account Balance ($):").grid(row=1, column=0, padx=5, pady=5)
        self.balance_var = tk.StringVar(value='10000')
        balance_entry = ttk.Entry(control_frame, textvariable=self.balance_var, width=10)
        balance_entry.grid(row=1, column=1, padx=5, pady=5)
        
        # Buttons
        ttk.Button(control_frame, text="Get Trading Signals", 
                  command=self.get_trading_signals).grid(row=1, column=2, padx=5, pady=5)
        
        ttk.Button(control_frame, text="Start Auto-Trading", 
                  command=self.start_auto_signals).grid(row=1, column=3, padx=5, pady=5)
        
        # Results frame with better layout
        results_frame = ttk.LabelFrame(parent, text="Trading Analysis & Signals")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create text widget with scrollbar
        text_frame = ttk.Frame(results_frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.results_text = tk.Text(text_frame, height=25, font=('Consolas', 10))
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready for trading analysis...")
        status_bar = ttk.Label(parent, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(fill=tk.X, pady=(5, 0))
        
    def create_settings_tab(self, parent):
        # Risk management settings
        risk_frame = ttk.LabelFrame(parent, text="Risk Management")
        risk_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(risk_frame, text="This tab contains risk management settings").pack(pady=20)
        
    def log_message(self, message):
        """Enhanced logging with colors and formatting"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Add message with timestamp
        self.results_text.insert(tk.END, f"[{timestamp}] {message}\n")
        
        # Auto-scroll to bottom
        self.results_text.see(tk.END)
        self.root.update()
    
    def get_trading_signals(self):
        """Main function to get comprehensive trading signals"""
        try:
            self.status_var.set("Analyzing market...")
            self.log_message("=" * 80)
            self.log_message("🔥 STARTING ENHANCED TRADING ANALYSIS")
            self.log_message("=" * 80)
            
            # Get parameters
            currency_pair = self.currency_var.get()
            symbol = self.predictor.currency_pairs[currency_pair]
            period = self.period_var.get()
            interval = self.interval_var.get()
            account_balance = float(self.balance_var.get())
            
            self.log_message(f"📊 MARKET: {currency_pair}")
            self.log_message(f"💰 ACCOUNT BALANCE: ${account_balance:,.2f}")
            self.log_message(f"⏰ TIMEFRAME: {interval} | PERIOD: {period}")
            self.log_message("")
            
            # Fetch data
            self.status_var.set("Fetching market data...")
            self.log_message("📡 Fetching real-time market data...")
            
            data = self.predictor.fetch_data(symbol, period, interval)
            if data is None or data.empty:
                raise ValueError("No market data received")
            
            self.log_message(f"✅ Retrieved {len(data)} candles of market data")
            
            # Prepare features
            self.status_var.set("Calculating technical indicators...")
            data_with_features, features = self.predictor.prepare_enhanced_features(data)
            
            # Train model
            self.status_var.set("Training AI prediction model...")
            self.log_message("🤖 Training advanced AI prediction model...")
            clean_data = self.predictor.train_enhanced_model(data_with_features, features)
            
            # Make predictions
            self.status_var.set("Generating predictions...")
            predictions = self.predictor.predict_multiple_candles(clean_data, features, 5)
            
            # Generate trading signals
            self.status_var.set("Generating trading signals...")
            signals = self.predictor.generate_trading_signals(data, predictions, currency_pair, account_balance)
            
            # Display comprehensive results
            self.display_comprehensive_analysis(currency_pair, data, predictions, signals)
            
            self.status_var.set("Analysis complete - Signals ready!")
            
        except Exception as e:
            error_msg = f"❌ ERROR: {str(e)}"
            self.log_message(error_msg)
            self.status_var.set("Analysis failed")
            messagebox.showerror("Error", error_msg)
    
    def display_comprehensive_analysis(self, pair_name, data, predictions, signals):
        """Display comprehensive trading analysis"""
        
        # Market Overview
        self.log_message("📈 CURRENT MARKET OVERVIEW")
        self.log_message("-" * 40)
        current_price = predictions['current_price']
        market_analysis = signals['market_analysis']
        
        self.log_message(f"Current Price: {current_price:.4f}")
        self.log_message(f"Market Trend: {market_analysis['trend']}")
        self.log_message(f"RSI (14): {market_analysis['rsi']:.2f}")
        self.log_message(f"ATR: {market_analysis['atr']:.4f}")
        self.log_message(f"Volatility: {market_analysis['volatility']:.2%}")
        self.log_message(f"Volume Ratio: {market_analysis['volume_ratio']:.2f}")
        self.log_message("")
        
        # Multi-Candle Predictions
        self.log_message("🔮 NEXT 5 CANDLES PREDICTION")
        self.log_message("-" * 50)
        
        for i in range(1, 6):
            candle = predictions[f'candle_{i}']
            change = candle['Close'] - current_price
            change_pct = (change / current_price) * 100
            
            self.log_message(f"Candle {i}: O:{candle['Open']:.4f} H:{candle['High']:.4f} L:{candle['Low']:.4f} C:{candle['Close']:.4f}")
            self.log_message(f"         Change: {change:+.4f} ({change_pct:+.2f}%)")
        
        self.log_message("")
        
        # Trading Signals for Each Risk Level
        self.log_message("🎯 TRADING SIGNALS & POSITION SIZING")
        self.log_message("=" * 60)
        
        for risk_level in ['conservative', 'moderate', 'aggressive']:
            signal_data = signals[risk_level]
            
            self.log_message(f"")
            self.log_message(f"📊 {risk_level.upper()} STRATEGY")
            self.log_message("-" * 30)
            
            self.log_message(f"🔴 SIGNAL: {signal_data['signal_type']}")
            self.log_message(f"📍 Entry Price: {signal_data['entry_price']:.4f}")
            self.log_message(f"🛑 Stop Loss: {signal_data['stop_loss']:.4f}")
            self.log_message(f"🎯 Take Profit 1: {signal_data['take_profit_1']:.4f}")
            self.log_message(f"🎯 Take Profit 2: {signal_data['take_profit_2']:.4f}")
            self.log_message(f"")
            self.log_message(f"💼 POSITION SIZING:")
            self.log_message(f"   Lot Size: {signal_data['lot_size']:.2f}")
            self.log_message(f"   Risk Amount: ${signal_data['risk_amount']:.2f}")
            self.log_message(f"")
            self.log_message(f"💰 PROFIT POTENTIAL:")
            self.log_message(f"   TP1 Profit: ${signal_data['potential_profit_1']:.2f}")
            self.log_message(f"   TP2 Profit: ${signal_data['potential_profit_2']:.2f}")
            self.log_message(f"   Risk/Reward 1: {signal_data['risk_reward_1']:.2f}")
            self.log_message(f"   Risk/Reward 2: {signal_data['risk_reward_2']:.2f}")
            self.log_message(f"")
            self.log_message(f"🎲 CONFIDENCE: {signal_data['confidence']:.0f}%")
        
        # MetaTrader 5 Ready Signals
        self.log_message("")
        self.log_message("🔥 MT5 READY TRADING SIGNALS")
        self.log_message("=" * 60)
        
        moderate_signal = signals['moderate']  # Use moderate as default
        
        self.log_message(f"Copy & Paste to MT5:")
        self.log_message(f"Symbol: {pair_name}")
        self.log_message(f"Action: {moderate_signal['signal_type']}")
        self.log_message(f"Volume: {moderate_signal['lot_size']}")
        self.log_message(f"Entry: {moderate_signal['entry_price']:.4f}")
        self.log_message(f"SL: {moderate_signal['stop_loss']:.4f}")
        self.log_message(f"TP1: {moderate_signal['take_profit_1']:.4f}")
        self.log_message(f"TP2: {moderate_signal['take_profit_2']:.4f}")
        
        # Risk Warning
        self.log_message("")
        self.log_message("⚠️  RISK WARNING")
        self.log_message("-" * 20)
        self.log_message("Trading involves significant risk of loss.")
        self.log_message("Never risk more than you can afford to lose.")
        self.log_message("These are AI predictions, not financial advice.")
        
        self.log_message("")
        self.log_message("✅ Analysis Complete - Signals Generated!")
        self.log_message("=" * 80)
        
    def start_auto_signals(self):
        """Start automatic signal generation"""
        self.log_message("🤖 Starting Auto-Trading Signals...")
        self.log_message("Signals will update every 15 minutes")
        
        def auto_update():
            while True:
                try:
                    self.get_trading_signals()
                    time.sleep(900)  # 15 minutes
                except Exception as e:
                    self.log_message(f"Auto-update error: {e}")
                    time.sleep(60)  # Retry in 1 minute
        
        # Start in separate thread
        thread = threading.Thread(target=auto_update, daemon=True)
        thread.start()
        
    def export_signals(self):
        """Export signals to file"""
        try:
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
            )
            
            if filename:
                with open(filename, 'w') as f:
                    f.write(self.results_text.get(1.0, tk.END))
                
                self.log_message(f"Signals exported to: {filename}")
                messagebox.showinfo("Export Complete", f"Signals saved to {filename}")
                
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

def main():
    """Main function to run the application"""
    try:
        app = EnhancedForexGUI()
        app.root.mainloop()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Application Error", str(e))

if __name__ == "__main__":
    main()
