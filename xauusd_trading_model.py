"""
XAU/USD (Gold) Predictive Trading Model
========================================
A comprehensive end-to-end solution for gold price prediction using deep learning.

Features:
- Technical indicator feature engineering (RSI, MACD, Bollinger Bands, etc.)
- LSTM/GRU and Transformer-based models
- Walk-forward validation with proper time-series splits
- Backtesting framework with transaction cost simulation
- Performance metrics (Sharpe ratio, drawdown, win rate, profit factor)

Optimized for Kaggle GPU/TPU with checkpointing and efficient data loading.

Author: AI Trading Assistant
Date: 2026-01-31
"""

# =============================================================================
# IMPORTS AND CONFIGURATION
# =============================================================================

import os
import gc
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, List, Dict, Optional, Union
from dataclasses import dataclass, field
import json
import pickle

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Deep Learning
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau

# Sklearn
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_squared_error, mean_absolute_error
)
from sklearn.utils.class_weight import compute_class_weight

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Progress tracking
from tqdm.auto import tqdm

# Set random seeds for reproducibility
def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class TradingConfig:
    """Configuration for the trading model."""
    # Data paths
    data_path: str = "/kaggle/input/gold-xauusd-ohlc-1min/xauusd_1min.csv"
    checkpoint_dir: str = "/kaggle/working/checkpoints"
    results_dir: str = "/kaggle/working/results"

    # Feature engineering
    lookback_window: int = 60  # 60 minutes of history
    prediction_horizon: int = 10  # Predict 10 minutes ahead

    # Technical indicators periods
    rsi_periods: List[int] = field(default_factory=lambda: [7, 14, 21])
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    ema_periods: List[int] = field(default_factory=lambda: [5, 10, 20, 50, 100])

    # Classification thresholds (in percentage)
    buy_threshold: float = 0.05  # 0.05% up = buy signal
    sell_threshold: float = -0.05  # 0.05% down = sell signal

    # Model architecture
    model_type: str = "transformer"  # "lstm", "gru", or "transformer"
    hidden_size: int = 128
    num_layers: int = 3
    num_heads: int = 8  # For transformer
    dropout: float = 0.2

    # Training
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    num_epochs: int = 50
    early_stopping_patience: int = 10
    gradient_clip: float = 1.0

    # Walk-forward validation
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    walk_forward_folds: int = 5

    # Backtesting
    spread_pips: float = 0.2  # Typical XAU/USD spread in dollars
    pip_value: float = 0.01  # 1 pip = $0.01 for XAU/USD
    position_size: float = 1.0  # Number of lots
    initial_capital: float = 10000.0

    # Data loading optimization
    chunk_size: int = 500000  # For memory-efficient loading
    num_workers: int = 2
    pin_memory: bool = True

    def __post_init__(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)


config = TradingConfig()


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

class DataLoader_OHLC:
    """Efficient data loader for large OHLC datasets."""

    def __init__(self, config: TradingConfig):
        self.config = config

    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load OHLC data efficiently using chunked reading.

        Args:
            file_path: Path to CSV file (uses config path if None)

        Returns:
            DataFrame with OHLC data
        """
        path = file_path or self.config.data_path
        print(f"Loading data from: {path}")

        # Read in chunks for memory efficiency
        chunks = []
        chunk_iter = pd.read_csv(
            path,
            chunksize=self.config.chunk_size,
            parse_dates=['timestamp'] if 'timestamp' in pd.read_csv(path, nrows=1).columns else None
        )

        for i, chunk in enumerate(tqdm(chunk_iter, desc="Loading chunks")):
            chunks.append(chunk)

        df = pd.concat(chunks, ignore_index=True)
        print(f"Loaded {len(df):,} rows")

        # Clean memory
        del chunks
        gc.collect()

        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess OHLC data.

        Args:
            df: Raw OHLC DataFrame

        Returns:
            Preprocessed DataFrame
        """
        df = df.copy()

        # Standardize column names
        column_mapping = {
            'Timestamp': 'timestamp', 'Time': 'timestamp', 'Date': 'timestamp',
            'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close',
            'Volume': 'volume', 'Vol': 'volume'
        }
        df.rename(columns=column_mapping, inplace=True)

        # Ensure required columns exist
        required = ['timestamp', 'open', 'high', 'low', 'close']
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        # Parse timestamp if needed
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Sort by timestamp
        df.sort_values('timestamp', inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Remove duplicates
        df.drop_duplicates(subset=['timestamp'], keep='first', inplace=True)

        # Handle missing values
        df['open'].fillna(method='ffill', inplace=True)
        df['high'].fillna(method='ffill', inplace=True)
        df['low'].fillna(method='ffill', inplace=True)
        df['close'].fillna(method='ffill', inplace=True)

        # Remove any remaining NaN rows
        df.dropna(subset=['open', 'high', 'low', 'close'], inplace=True)

        # Add volume if not present (use 1 as placeholder)
        if 'volume' not in df.columns:
            df['volume'] = 1.0

        # Validate data quality
        assert (df['high'] >= df['low']).all(), "High should be >= Low"
        assert (df['high'] >= df['open']).all(), "High should be >= Open"
        assert (df['high'] >= df['close']).all(), "High should be >= Close"
        assert (df['low'] <= df['open']).all(), "Low should be <= Open"
        assert (df['low'] <= df['close']).all(), "Low should be <= Close"

        print(f"Preprocessed data: {len(df):,} rows")
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        return df


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

class FeatureEngineer:
    """Technical indicator and feature engineering for trading."""

    def __init__(self, config: TradingConfig):
        self.config = config
        self.feature_names: List[str] = []

    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute various return measures."""
        df = df.copy()

        # Simple returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # High-Low range
        df['hl_range'] = (df['high'] - df['low']) / df['close']

        # Open-Close range
        df['oc_range'] = (df['close'] - df['open']) / df['open']

        return df

    def compute_rsi(self, series: pd.Series, period: int) -> pd.Series:
        """Compute Relative Strength Index."""
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss.replace(0, np.inf)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def compute_macd(self, series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Compute MACD indicator."""
        exp1 = series.ewm(span=self.config.macd_fast, adjust=False).mean()
        exp2 = series.ewm(span=self.config.macd_slow, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=self.config.macd_signal, adjust=False).mean()
        histogram = macd - signal
        return macd, signal, histogram

    def compute_bollinger_bands(self, series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Compute Bollinger Bands."""
        sma = series.rolling(window=self.config.bb_period).mean()
        std = series.rolling(window=self.config.bb_period).std()
        upper = sma + (self.config.bb_std * std)
        lower = sma - (self.config.bb_std * std)
        return upper, sma, lower

    def compute_atr(self, df: pd.DataFrame, period: int = None) -> pd.Series:
        """Compute Average True Range."""
        period = period or self.config.atr_period
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())

        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr

    def compute_stochastic(self, df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Compute Stochastic Oscillator."""
        lowest_low = df['low'].rolling(window=k_period).min()
        highest_high = df['high'].rolling(window=k_period).max()

        k = 100 * (df['close'] - lowest_low) / (highest_high - lowest_low)
        d = k.rolling(window=d_period).mean()
        return k, d

    def compute_williams_r(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Compute Williams %R."""
        highest_high = df['high'].rolling(window=period).max()
        lowest_low = df['low'].rolling(window=period).min()

        wr = -100 * (highest_high - df['close']) / (highest_high - lowest_low)
        return wr

    def compute_cci(self, df: pd.DataFrame, period: int = 20) -> pd.Series:
        """Compute Commodity Channel Index."""
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        sma = typical_price.rolling(window=period).mean()
        mad = typical_price.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        cci = (typical_price - sma) / (0.015 * mad)
        return cci

    def compute_momentum(self, series: pd.Series, periods: List[int] = None) -> Dict[str, pd.Series]:
        """Compute momentum indicators."""
        periods = periods or [5, 10, 20]
        momentum = {}
        for p in periods:
            momentum[f'mom_{p}'] = series.pct_change(periods=p)
            momentum[f'roc_{p}'] = ((series - series.shift(p)) / series.shift(p)) * 100
        return momentum

    def compute_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute volatility measures."""
        df = df.copy()

        # Historical volatility (annualized)
        for window in [5, 10, 20, 50]:
            df[f'volatility_{window}'] = df['returns'].rolling(window=window).std() * np.sqrt(252 * 24 * 60)

        # Parkinson volatility (using high-low)
        for window in [5, 10, 20]:
            hl_log = np.log(df['high'] / df['low'])
            df[f'parkinson_vol_{window}'] = np.sqrt(
                (1 / (4 * np.log(2))) * (hl_log ** 2).rolling(window=window).mean()
            )

        # Garman-Klass volatility
        log_hl = np.log(df['high'] / df['low']) ** 2
        log_co = np.log(df['close'] / df['open']) ** 2
        df['gk_volatility'] = np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)

        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        df = df.copy()

        # Extract time components
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week.astype(int)

        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Trading session flags (approximate)
        # Asian: 00:00-09:00 UTC, European: 07:00-16:00 UTC, US: 13:00-22:00 UTC
        df['is_asian_session'] = ((df['hour'] >= 0) & (df['hour'] < 9)).astype(int)
        df['is_european_session'] = ((df['hour'] >= 7) & (df['hour'] < 16)).astype(int)
        df['is_us_session'] = ((df['hour'] >= 13) & (df['hour'] < 22)).astype(int)
        df['is_overlap'] = (df['is_european_session'] & df['is_us_session']).astype(int)

        return df

    def add_price_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add candlestick pattern features."""
        df = df.copy()

        # Body and shadow sizes
        df['body_size'] = np.abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        df['body_ratio'] = df['body_size'] / (df['high'] - df['low'] + 1e-10)

        # Bullish/Bearish
        df['is_bullish'] = (df['close'] > df['open']).astype(int)

        # Doji (small body relative to range)
        df['is_doji'] = (df['body_ratio'] < 0.1).astype(int)

        # Hammer/Shooting star
        df['is_hammer'] = (
            (df['lower_shadow'] > 2 * df['body_size']) &
            (df['upper_shadow'] < df['body_size'])
        ).astype(int)

        return df

    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all technical indicators and features."""
        print("Computing features...")
        df = df.copy()

        # Returns
        df = self.compute_returns(df)

        # RSI for multiple periods
        for period in self.config.rsi_periods:
            df[f'rsi_{period}'] = self.compute_rsi(df['close'], period)

        # MACD
        macd, signal, histogram = self.compute_macd(df['close'])
        df['macd'] = macd
        df['macd_signal'] = signal
        df['macd_histogram'] = histogram

        # Bollinger Bands
        upper, middle, lower = self.compute_bollinger_bands(df['close'])
        df['bb_upper'] = upper
        df['bb_middle'] = middle
        df['bb_lower'] = lower
        df['bb_width'] = (upper - lower) / middle
        df['bb_position'] = (df['close'] - lower) / (upper - lower + 1e-10)

        # ATR
        df['atr'] = self.compute_atr(df)
        df['atr_ratio'] = df['atr'] / df['close']

        # Stochastic
        stoch_k, stoch_d = self.compute_stochastic(df)
        df['stoch_k'] = stoch_k
        df['stoch_d'] = stoch_d

        # Williams %R
        df['williams_r'] = self.compute_williams_r(df)

        # CCI
        df['cci'] = self.compute_cci(df)

        # Moving averages
        for period in self.config.ema_periods:
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
            df[f'ema_{period}_dist'] = (df['close'] - df[f'ema_{period}']) / df[f'ema_{period}']

        # SMA
        for period in [10, 20, 50]:
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
            df[f'sma_{period}_dist'] = (df['close'] - df[f'sma_{period}']) / df[f'sma_{period}']

        # Momentum
        momentum_features = self.compute_momentum(df['close'])
        for name, series in momentum_features.items():
            df[name] = series

        # Volatility
        df = self.compute_volatility(df)

        # Time features
        df = self.add_time_features(df)

        # Price patterns
        df = self.add_price_patterns(df)

        # Lagged features
        for lag in [1, 2, 3, 5, 10]:
            df[f'close_lag_{lag}'] = df['close'].shift(lag)
            df[f'returns_lag_{lag}'] = df['returns'].shift(lag)
            df[f'volume_lag_{lag}'] = df['volume'].shift(lag)

        # Rolling statistics
        for window in [5, 10, 20]:
            df[f'close_rolling_mean_{window}'] = df['close'].rolling(window=window).mean()
            df[f'close_rolling_std_{window}'] = df['close'].rolling(window=window).std()
            df[f'close_rolling_min_{window}'] = df['close'].rolling(window=window).min()
            df[f'close_rolling_max_{window}'] = df['close'].rolling(window=window).max()
            df[f'returns_rolling_mean_{window}'] = df['returns'].rolling(window=window).mean()
            df[f'returns_rolling_std_{window}'] = df['returns'].rolling(window=window).std()

        # Price position in range
        df['price_position_20'] = (df['close'] - df['close_rolling_min_20']) / (
            df['close_rolling_max_20'] - df['close_rolling_min_20'] + 1e-10
        )

        # Store feature names (excluding timestamp, OHLCV, and target)
        exclude_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'target', 'future_return']
        self.feature_names = [col for col in df.columns if col not in exclude_cols]

        print(f"Total features: {len(self.feature_names)}")

        return df


# =============================================================================
# TARGET GENERATION
# =============================================================================

class TargetGenerator:
    """Generate target labels for trading signals."""

    def __init__(self, config: TradingConfig):
        self.config = config

    def create_classification_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create classification target (buy/sell/hold).

        Target classes:
        - 0: Hold (return within thresholds)
        - 1: Buy (return > buy_threshold)
        - 2: Sell (return < sell_threshold)
        """
        df = df.copy()

        # Compute future return
        df['future_return'] = (
            df['close'].shift(-self.config.prediction_horizon) / df['close'] - 1
        ) * 100  # Convert to percentage

        # Create labels
        conditions = [
            df['future_return'] > self.config.buy_threshold,
            df['future_return'] < self.config.sell_threshold
        ]
        choices = [1, 2]  # 1 = Buy, 2 = Sell
        df['target'] = np.select(conditions, choices, default=0)  # 0 = Hold

        # Print class distribution
        print("\nClass distribution:")
        print(df['target'].value_counts(normalize=True).sort_index())

        return df

    def create_regression_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create regression target (future return)."""
        df = df.copy()
        df['target'] = (
            df['close'].shift(-self.config.prediction_horizon) / df['close'] - 1
        )
        return df


# =============================================================================
# DATASET CLASSES
# =============================================================================

class TradingDataset(Dataset):
    """PyTorch Dataset for trading data."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        lookback: int,
        is_classification: bool = True
    ):
        self.features = torch.FloatTensor(features)
        self.targets = torch.LongTensor(targets) if is_classification else torch.FloatTensor(targets)
        self.lookback = lookback
        self.is_classification = is_classification

    def __len__(self) -> int:
        return len(self.features) - self.lookback + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx:idx + self.lookback]
        y = self.targets[idx + self.lookback - 1]
        return x, y


class DataPreparer:
    """Prepare data for training."""

    def __init__(self, config: TradingConfig, feature_names: List[str]):
        self.config = config
        self.feature_names = feature_names
        self.scaler = RobustScaler()
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit scaler and transform features."""
        features = df[self.feature_names].values
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = self.scaler.fit_transform(features)
        self.is_fitted = True
        return scaled

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted scaler."""
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit_transform first.")
        features = df[self.feature_names].values
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return self.scaler.transform(features)

    def create_dataloaders(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        is_classification: bool = True
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Create DataLoaders for train/val/test sets."""

        # Scale features
        train_features = self.fit_transform(train_df)
        val_features = self.transform(val_df)
        test_features = self.transform(test_df)

        # Get targets
        train_targets = train_df['target'].values
        val_targets = val_df['target'].values
        test_targets = test_df['target'].values

        # Create datasets
        train_dataset = TradingDataset(
            train_features, train_targets,
            self.config.lookback_window, is_classification
        )
        val_dataset = TradingDataset(
            val_features, val_targets,
            self.config.lookback_window, is_classification
        )
        test_dataset = TradingDataset(
            test_features, test_targets,
            self.config.lookback_window, is_classification
        )

        # Create DataLoaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            drop_last=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory
        )

        return train_loader, val_loader, test_loader


# =============================================================================
# MODEL ARCHITECTURES
# =============================================================================

class LSTMModel(nn.Module):
    """LSTM-based model for time series classification/regression."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 3,
        bidirectional: bool = True
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size

        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LSTM forward
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        # Attention mechanism
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)

        # Classification
        output = self.classifier(context)
        return output


class GRUModel(nn.Module):
    """GRU-based model for time series classification/regression."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 3,
        bidirectional: bool = True
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        gru_output_size = hidden_size * 2 if bidirectional else hidden_size

        self.attention = nn.Sequential(
            nn.Linear(gru_output_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(gru_output_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x)
        attn_weights = F.softmax(self.attention(gru_out), dim=1)
        context = torch.sum(attn_weights * gru_out, dim=1)
        output = self.classifier(context)
        return output


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerModel(nn.Module):
    """Transformer-based model for time series classification."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.2,
        num_classes: int = 3,
        max_seq_len: int = 100
    ):
        super().__init__()

        self.hidden_size = hidden_size

        # Input projection
        self.input_projection = nn.Linear(input_size, hidden_size)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(hidden_size, max_seq_len, dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project input
        x = self.input_projection(x)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Transformer encoder
        x = self.transformer_encoder(x)

        # Use last token or mean pooling
        x = x.mean(dim=1)  # Mean pooling over sequence

        # Classification
        output = self.classifier(x)
        return output


def create_model(
    model_type: str,
    input_size: int,
    config: TradingConfig,
    num_classes: int = 3
) -> nn.Module:
    """Factory function to create models."""

    if model_type == "lstm":
        model = LSTMModel(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            num_classes=num_classes
        )
    elif model_type == "gru":
        model = GRUModel(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            num_classes=num_classes
        )
    elif model_type == "transformer":
        model = TransformerModel(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            dropout=config.dropout,
            num_classes=num_classes,
            max_seq_len=config.lookback_window
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model.to(DEVICE)


# =============================================================================
# TRAINING
# =============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class Trainer:
    """Training loop with validation and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        config: TradingConfig,
        class_weights: Optional[torch.Tensor] = None
    ):
        self.model = model
        self.config = config
        self.class_weights = class_weights

        # Loss function
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # Scheduler
        self.scheduler = None  # Will be set in train()

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            mode='max'  # Maximize F1 score
        )

        # History
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': []
        }

        self.best_model_state = None
        self.best_val_f1 = 0.0

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        pbar = tqdm(train_loader, desc="Training", leave=False)
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.item()

            # Store predictions
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)

        return avg_loss, acc, f1

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_probs = []

        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)

            total_loss += loss.item()
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        avg_loss = total_loss / len(val_loader)
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)

        return avg_loss, acc, f1, np.array(all_preds), np.array(all_targets)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: Optional[int] = None
    ) -> Dict:
        """Full training loop."""
        num_epochs = num_epochs or self.config.num_epochs

        # Setup scheduler
        total_steps = len(train_loader) * num_epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.config.learning_rate,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos'
        )

        print(f"\nStarting training for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            # Training
            train_loss, train_acc, train_f1 = self.train_epoch(train_loader)

            # Validation
            val_loss, val_acc, val_f1, val_preds, val_targets = self.validate(val_loader)

            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_f1'].append(val_f1)

            # Save best model
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_model_state = self.model.state_dict().copy()
                self.save_checkpoint(epoch, val_f1)

            # Print progress
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")

            # Early stopping
            if self.early_stopping(val_f1):
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"\nLoaded best model with Val F1: {self.best_val_f1:.4f}")

        return self.history

    def save_checkpoint(self, epoch: int, val_f1: float):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_f1': val_f1,
            'history': self.history
        }
        path = os.path.join(self.config.checkpoint_dir, f'checkpoint_best.pt')
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=DEVICE)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']} with Val F1: {checkpoint['val_f1']:.4f}")


# =============================================================================
# WALK-FORWARD VALIDATION
# =============================================================================

class WalkForwardValidator:
    """Walk-forward validation for time series."""

    def __init__(self, config: TradingConfig):
        self.config = config
        self.fold_results = []

    def create_folds(
        self,
        df: pd.DataFrame,
        n_folds: int = None
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """
        Create walk-forward folds.

        Each fold uses expanding training window with fixed validation/test windows.
        """
        n_folds = n_folds or self.config.walk_forward_folds
        n_samples = len(df)

        # Minimum training size (50% of data)
        min_train_size = int(n_samples * 0.5)

        # Size of each validation/test window
        fold_size = (n_samples - min_train_size) // n_folds
        val_size = int(fold_size * 0.5)
        test_size = fold_size - val_size

        folds = []

        for i in range(n_folds):
            # Training: from start to current position
            train_end = min_train_size + i * fold_size

            # Validation: next val_size samples
            val_start = train_end
            val_end = val_start + val_size

            # Test: next test_size samples
            test_start = val_end
            test_end = test_start + test_size

            if test_end > n_samples:
                break

            train_df = df.iloc[:train_end].copy()
            val_df = df.iloc[val_start:val_end].copy()
            test_df = df.iloc[test_start:test_end].copy()

            folds.append((train_df, val_df, test_df))

            print(f"Fold {i+1}: Train {len(train_df):,} | Val {len(val_df):,} | Test {len(test_df):,}")

        return folds

    def run_walk_forward(
        self,
        df: pd.DataFrame,
        feature_names: List[str],
        model_factory: callable
    ) -> Dict:
        """Run walk-forward validation."""
        folds = self.create_folds(df)

        all_test_preds = []
        all_test_targets = []
        all_test_probs = []

        for fold_idx, (train_df, val_df, test_df) in enumerate(folds):
            print(f"\n{'='*50}")
            print(f"Fold {fold_idx + 1}/{len(folds)}")
            print(f"{'='*50}")

            # Prepare data
            preparer = DataPreparer(self.config, feature_names)
            train_loader, val_loader, test_loader = preparer.create_dataloaders(
                train_df, val_df, test_df
            )

            # Compute class weights (handle case where not all classes are present)
            train_targets = train_df['target'].values
            unique_classes = np.unique(train_targets)
            all_classes = np.array([0, 1, 2])  # Hold, Buy, Sell

            if len(unique_classes) < 3:
                class_weights = torch.ones(3)
            else:
                weights = compute_class_weight('balanced', classes=all_classes, y=train_targets)
                class_weights = torch.FloatTensor(weights)

            # Create and train model
            model = model_factory(len(feature_names))
            trainer = Trainer(model, self.config, class_weights)
            history = trainer.train(train_loader, val_loader)

            # Evaluate on test set
            test_loss, test_acc, test_f1, test_preds, test_targets = trainer.validate(test_loader)

            print(f"\nFold {fold_idx + 1} Test Results:")
            print(f"  Loss: {test_loss:.4f}, Acc: {test_acc:.4f}, F1: {test_f1:.4f}")

            # Store results
            self.fold_results.append({
                'fold': fold_idx + 1,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'test_f1': test_f1,
                'history': history
            })

            all_test_preds.extend(test_preds)
            all_test_targets.extend(test_targets)

            # Clean up
            del model, trainer
            gc.collect()
            torch.cuda.empty_cache()

        # Aggregate results
        all_test_preds = np.array(all_test_preds)
        all_test_targets = np.array(all_test_targets)

        overall_results = {
            'accuracy': accuracy_score(all_test_targets, all_test_preds),
            'f1_weighted': f1_score(all_test_targets, all_test_preds, average='weighted', zero_division=0),
            'precision_weighted': precision_score(all_test_targets, all_test_preds, average='weighted', zero_division=0),
            'recall_weighted': recall_score(all_test_targets, all_test_preds, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(all_test_targets, all_test_preds),
            'fold_results': self.fold_results,
            'predictions': all_test_preds,
            'targets': all_test_targets
        }

        print("\n" + "="*50)
        print("OVERALL WALK-FORWARD RESULTS")
        print("="*50)
        print(f"Accuracy: {overall_results['accuracy']:.4f}")
        print(f"F1 (weighted): {overall_results['f1_weighted']:.4f}")
        print(f"Precision (weighted): {overall_results['precision_weighted']:.4f}")
        print(f"Recall (weighted): {overall_results['recall_weighted']:.4f}")

        return overall_results


# =============================================================================
# BACKTESTING
# =============================================================================

class Backtester:
    """Backtesting framework with transaction costs."""

    def __init__(self, config: TradingConfig):
        self.config = config
        self.results = None

    def run_backtest(
        self,
        df: pd.DataFrame,
        predictions: np.ndarray,
        targets: np.ndarray = None
    ) -> Dict:
        """
        Run backtest with transaction costs.

        Args:
            df: DataFrame with price data (must have 'close' column)
            predictions: Model predictions (0=hold, 1=buy, 2=sell)
            targets: Optional true targets for comparison
        """
        # Align predictions with DataFrame
        start_idx = len(df) - len(predictions)
        df_backtest = df.iloc[start_idx:].copy()
        df_backtest['prediction'] = predictions
        df_backtest['signal'] = 0

        # Convert predictions to signals
        # 1 = long, -1 = short, 0 = no position
        df_backtest.loc[df_backtest['prediction'] == 1, 'signal'] = 1  # Buy
        df_backtest.loc[df_backtest['prediction'] == 2, 'signal'] = -1  # Sell

        # Initialize tracking variables
        capital = self.config.initial_capital
        position = 0  # Current position (1, -1, or 0)
        entry_price = 0.0

        # Results storage
        equity_curve = [capital]
        positions = []
        trades = []

        spread_cost = self.config.spread_pips  # In dollars per unit

        for i in range(len(df_backtest)):
            current_price = df_backtest.iloc[i]['close']
            signal = df_backtest.iloc[i]['signal']

            # Check for position changes
            if signal != position:
                # Close existing position
                if position != 0:
                    if position == 1:  # Long position
                        pnl = (current_price - entry_price - spread_cost) * self.config.position_size
                    else:  # Short position
                        pnl = (entry_price - current_price - spread_cost) * self.config.position_size

                    capital += pnl
                    trades.append({
                        'entry_price': entry_price,
                        'exit_price': current_price,
                        'direction': 'long' if position == 1 else 'short',
                        'pnl': pnl,
                        'return_pct': (pnl / self.config.initial_capital) * 100
                    })

                # Open new position
                if signal != 0:
                    position = signal
                    entry_price = current_price + (spread_cost / 2)  # Account for spread
                else:
                    position = 0
                    entry_price = 0.0

            equity_curve.append(capital)
            positions.append(position)

        # Close final position
        if position != 0:
            current_price = df_backtest.iloc[-1]['close']
            if position == 1:
                pnl = (current_price - entry_price - spread_cost) * self.config.position_size
            else:
                pnl = (entry_price - current_price - spread_cost) * self.config.position_size
            capital += pnl
            equity_curve[-1] = capital

        # Calculate metrics
        equity_curve = np.array(equity_curve)
        returns = np.diff(equity_curve) / equity_curve[:-1]
        returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)

        # Sharpe Ratio (annualized, assuming 1-min bars)
        minutes_per_year = 252 * 24 * 60
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(minutes_per_year)
        else:
            sharpe_ratio = 0.0

        # Maximum Drawdown
        peak = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - peak) / peak
        max_drawdown = np.min(drawdown)

        # Win Rate and Profit Factor
        if len(trades) > 0:
            trades_df = pd.DataFrame(trades)
            winning_trades = trades_df[trades_df['pnl'] > 0]
            losing_trades = trades_df[trades_df['pnl'] < 0]

            win_rate = len(winning_trades) / len(trades_df)

            gross_profit = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
            gross_loss = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 1
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

            avg_win = winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0
            avg_loss = losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0
        else:
            win_rate = 0.0
            profit_factor = 0.0
            avg_win = 0.0
            avg_loss = 0.0

        # Total return
        total_return = (capital - self.config.initial_capital) / self.config.initial_capital * 100

        # Store results
        self.results = {
            'equity_curve': equity_curve,
            'returns': returns,
            'positions': positions,
            'trades': trades,
            'final_capital': capital,
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown * 100,  # As percentage
            'num_trades': len(trades),
            'win_rate': win_rate * 100,  # As percentage
            'profit_factor': profit_factor,
            'avg_win': avg_win,
            'avg_loss': avg_loss
        }

        # Print summary
        print("\n" + "="*50)
        print("BACKTEST RESULTS")
        print("="*50)
        print(f"Initial Capital: ${self.config.initial_capital:,.2f}")
        print(f"Final Capital: ${capital:,.2f}")
        print(f"Total Return: {total_return:.2f}%")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown*100:.2f}%")
        print(f"Number of Trades: {len(trades)}")
        print(f"Win Rate: {win_rate*100:.2f}%")
        print(f"Profit Factor: {profit_factor:.2f}")
        print(f"Average Win: ${avg_win:.2f}")
        print(f"Average Loss: ${avg_loss:.2f}")

        return self.results

    def plot_results(self, save_path: Optional[str] = None):
        """Plot backtest results."""
        if self.results is None:
            raise ValueError("Run backtest first")

        fig, axes = plt.subplots(3, 2, figsize=(15, 12))

        # 1. Equity Curve
        ax1 = axes[0, 0]
        ax1.plot(self.results['equity_curve'], linewidth=1)
        ax1.axhline(y=self.config.initial_capital, color='r', linestyle='--', alpha=0.5)
        ax1.set_title('Equity Curve')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.grid(True, alpha=0.3)

        # 2. Drawdown
        ax2 = axes[0, 1]
        equity = self.results['equity_curve']
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak * 100
        ax2.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.5, color='red')
        ax2.set_title('Drawdown')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Drawdown (%)')
        ax2.grid(True, alpha=0.3)

        # 3. Returns Distribution
        ax3 = axes[1, 0]
        returns = self.results['returns'] * 100  # Convert to percentage
        ax3.hist(returns, bins=50, edgecolor='black', alpha=0.7)
        ax3.axvline(x=0, color='r', linestyle='--')
        ax3.set_title('Returns Distribution')
        ax3.set_xlabel('Return (%)')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)

        # 4. Trade PnL Distribution
        ax4 = axes[1, 1]
        if len(self.results['trades']) > 0:
            trade_pnls = [t['pnl'] for t in self.results['trades']]
            colors = ['green' if p > 0 else 'red' for p in trade_pnls]
            ax4.bar(range(len(trade_pnls)), trade_pnls, color=colors, alpha=0.7)
            ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.set_title('Trade PnL')
        ax4.set_xlabel('Trade Number')
        ax4.set_ylabel('PnL ($)')
        ax4.grid(True, alpha=0.3)

        # 5. Cumulative Returns
        ax5 = axes[2, 0]
        cum_returns = np.cumprod(1 + self.results['returns']) - 1
        ax5.plot(cum_returns * 100)
        ax5.set_title('Cumulative Returns')
        ax5.set_xlabel('Time')
        ax5.set_ylabel('Cumulative Return (%)')
        ax5.grid(True, alpha=0.3)

        # 6. Position Over Time (sample)
        ax6 = axes[2, 1]
        positions = self.results['positions']
        sample_size = min(10000, len(positions))
        sample_positions = positions[-sample_size:]
        ax6.plot(sample_positions, linewidth=0.5)
        ax6.set_title('Position Over Time (Last 10k bars)')
        ax6.set_xlabel('Time')
        ax6.set_ylabel('Position (-1=Short, 0=Flat, 1=Long)')
        ax6.set_ylim(-1.5, 1.5)
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved backtest plot to: {save_path}")

        plt.show()


# =============================================================================
# VISUALIZATION
# =============================================================================

class Visualizer:
    """Visualization utilities for model analysis."""

    @staticmethod
    def plot_training_history(history: Dict, save_path: Optional[str] = None):
        """Plot training history."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Loss
        axes[0].plot(history['train_loss'], label='Train')
        axes[0].plot(history['val_loss'], label='Validation')
        axes[0].set_title('Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(history['train_acc'], label='Train')
        axes[1].plot(history['val_acc'], label='Validation')
        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # F1 Score
        axes[2].plot(history['train_f1'], label='Train')
        axes[2].plot(history['val_f1'], label='Validation')
        axes[2].set_title('F1 Score')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('F1')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.show()

    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray, save_path: Optional[str] = None):
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Hold', 'Buy', 'Sell'],
            yticklabels=['Hold', 'Buy', 'Sell']
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.show()

    @staticmethod
    def plot_feature_importance(
        model: nn.Module,
        feature_names: List[str],
        sample_data: torch.Tensor,
        top_n: int = 20,
        save_path: Optional[str] = None
    ):
        """
        Estimate feature importance using gradient-based method.
        """
        model.eval()
        sample_data = sample_data.to(DEVICE)
        sample_data.requires_grad = True

        # Forward pass
        outputs = model(sample_data)
        outputs = outputs.mean()

        # Backward pass
        outputs.backward()

        # Get gradients
        gradients = sample_data.grad.abs().mean(dim=(0, 1)).cpu().numpy()

        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': gradients
        })
        importance_df = importance_df.sort_values('importance', ascending=False).head(top_n)

        # Plot
        plt.figure(figsize=(10, 8))
        plt.barh(importance_df['feature'], importance_df['importance'])
        plt.xlabel('Importance (Gradient Magnitude)')
        plt.title(f'Top {top_n} Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.show()

        return importance_df


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def generate_sample_data(n_samples: int = 100000) -> pd.DataFrame:
    """
    Generate sample OHLC data for testing with realistic volatility.
    This is used when no real data is available.
    """
    print("Generating sample data for demonstration...")
    np.random.seed(42)

    # Start price
    price = 1800.0

    # Generate returns with realistic properties for XAU/USD
    # XAU/USD typically moves 0.5-2% per day, so ~0.001-0.003% per minute
    returns = np.random.normal(0, 0.0003, n_samples)  # Increased std for more signal

    # Add momentum/mean reversion patterns
    for i in range(1, len(returns)):
        returns[i] += 0.05 * returns[i-1]  # Slight momentum
        # Add occasional larger moves
        if np.random.random() < 0.01:  # 1% chance of larger move
            returns[i] += np.random.normal(0, 0.001)

    # Generate prices
    prices = price * np.exp(np.cumsum(returns))

    # Generate OHLC
    data = []
    start_time = datetime(2016, 1, 1)

    for i in range(n_samples):
        close = prices[i]
        volatility = abs(returns[i]) * 50 + 0.0005  # Base volatility

        # Random OHLC within realistic bounds
        high = close * (1 + np.random.uniform(0.0001, 0.001 + volatility))
        low = close * (1 - np.random.uniform(0.0001, 0.001 + volatility))
        open_price = low + np.random.uniform(0.2, 0.8) * (high - low)

        data.append({
            'timestamp': start_time + timedelta(minutes=i),
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': np.random.randint(100, 10000)
        })

    df = pd.DataFrame(data)
    print(f"Generated {len(df):,} sample rows")

    # Preview price statistics
    pct_changes = df['close'].pct_change().dropna() * 100
    print(f"Price change stats: Mean={pct_changes.mean():.4f}%, Std={pct_changes.std():.4f}%")

    return df


def run_pipeline(config: TradingConfig, data_path: Optional[str] = None, use_sample_data: bool = True):
    """
    Run the complete trading model pipeline.

    Args:
        config: TradingConfig object
        data_path: Path to CSV data file
        use_sample_data: If True, generate sample data for testing
    """
    print("="*60)
    print("XAU/USD TRADING MODEL PIPELINE")
    print("="*60)

    # =========================================================================
    # 1. Data Loading
    # =========================================================================
    print("\n[1/7] Loading Data...")

    if use_sample_data or data_path is None:
        df = generate_sample_data(n_samples=200000)  # ~139 days of 1-min data
    else:
        loader = DataLoader_OHLC(config)
        df = loader.load_data(data_path)
        df = loader.preprocess(df)

    print(f"Data shape: {df.shape}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # =========================================================================
    # 2. Feature Engineering
    # =========================================================================
    print("\n[2/7] Feature Engineering...")

    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.add_all_features(df)

    # =========================================================================
    # 3. Target Generation
    # =========================================================================
    print("\n[3/7] Creating Target Labels...")

    target_generator = TargetGenerator(config)
    df = target_generator.create_classification_target(df)

    # =========================================================================
    # 4. Data Cleaning
    # =========================================================================
    print("\n[4/7] Cleaning Data...")

    # Remove rows with NaN (from rolling windows and future returns)
    initial_len = len(df)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Removed {initial_len - len(df):,} rows with NaN values")
    print(f"Final dataset size: {len(df):,} rows")

    # =========================================================================
    # 5. Train/Validation/Test Split
    # =========================================================================
    print("\n[5/7] Splitting Data...")

    n_samples = len(df)
    train_size = int(n_samples * config.train_ratio)
    val_size = int(n_samples * config.val_ratio)

    train_df = df.iloc[:train_size].copy()
    val_df = df.iloc[train_size:train_size + val_size].copy()
    test_df = df.iloc[train_size + val_size:].copy()

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # =========================================================================
    # 6. Model Training
    # =========================================================================
    print("\n[6/7] Training Model...")

    # Prepare data
    feature_names = feature_engineer.feature_names
    preparer = DataPreparer(config, feature_names)
    train_loader, val_loader, test_loader = preparer.create_dataloaders(
        train_df, val_df, test_df
    )

    # Compute class weights (handle case where not all classes are present)
    train_targets = train_df['target'].values
    unique_classes = np.unique(train_targets)
    all_classes = np.array([0, 1, 2])  # Hold, Buy, Sell

    print(f"Classes in training data: {unique_classes}")

    if len(unique_classes) < 3:
        print("Warning: Not all classes present in training data. Using uniform weights.")
        class_weights = torch.ones(3)
    else:
        weights = compute_class_weight('balanced', classes=all_classes, y=train_targets)
        class_weights = torch.FloatTensor(weights)

    print(f"Class weights: {class_weights}")

    # Create model
    input_size = len(feature_names)
    model = create_model(config.model_type, input_size, config, num_classes=3)
    print(f"\nModel: {config.model_type.upper()}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    trainer = Trainer(model, config, class_weights)
    history = trainer.train(train_loader, val_loader)

    # Evaluate on test set
    print("\nEvaluating on Test Set...")
    test_loss, test_acc, test_f1, test_preds, test_targets = trainer.validate(test_loader)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        test_targets, test_preds,
        target_names=['Hold', 'Buy', 'Sell'],
        zero_division=0
    ))

    # =========================================================================
    # 7. Backtesting
    # =========================================================================
    print("\n[7/7] Running Backtest...")

    backtester = Backtester(config)
    backtest_results = backtester.run_backtest(test_df, test_preds, test_targets)

    # =========================================================================
    # Visualization
    # =========================================================================
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)

    # Training history
    Visualizer.plot_training_history(
        history,
        save_path=os.path.join(config.results_dir, 'training_history.png')
    )

    # Confusion matrix
    cm = confusion_matrix(test_targets, test_preds)
    Visualizer.plot_confusion_matrix(
        cm,
        save_path=os.path.join(config.results_dir, 'confusion_matrix.png')
    )

    # Backtest results
    backtester.plot_results(
        save_path=os.path.join(config.results_dir, 'backtest_results.png')
    )

    # Feature importance (using a sample batch)
    sample_batch = next(iter(test_loader))[0][:100]
    importance_df = Visualizer.plot_feature_importance(
        model, feature_names, sample_batch, top_n=20,
        save_path=os.path.join(config.results_dir, 'feature_importance.png')
    )

    # =========================================================================
    # Save Results
    # =========================================================================
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)

    results = {
        'config': {
            'model_type': config.model_type,
            'lookback_window': config.lookback_window,
            'prediction_horizon': config.prediction_horizon,
            'buy_threshold': config.buy_threshold,
            'sell_threshold': config.sell_threshold
        },
        'test_metrics': {
            'accuracy': float(test_acc),
            'f1_score': float(test_f1),
            'loss': float(test_loss)
        },
        'backtest_metrics': {
            'total_return': float(backtest_results['total_return']),
            'sharpe_ratio': float(backtest_results['sharpe_ratio']),
            'max_drawdown': float(backtest_results['max_drawdown']),
            'win_rate': float(backtest_results['win_rate']),
            'profit_factor': float(backtest_results['profit_factor']),
            'num_trades': int(backtest_results['num_trades'])
        },
        'feature_importance': importance_df.to_dict('records')
    }

    results_path = os.path.join(config.results_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to: {results_path}")

    # Save model
    model_path = os.path.join(config.checkpoint_dir, 'final_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config.__dict__,
        'feature_names': feature_names,
        'scaler': preparer.scaler
    }, model_path)
    print(f"Saved model to: {model_path}")

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)

    return model, results, backtest_results


# =============================================================================
# WALK-FORWARD PIPELINE
# =============================================================================

def run_walk_forward_pipeline(config: TradingConfig, data_path: Optional[str] = None, use_sample_data: bool = True):
    """
    Run complete pipeline with walk-forward validation.
    """
    print("="*60)
    print("XAU/USD WALK-FORWARD VALIDATION PIPELINE")
    print("="*60)

    # Load and prepare data
    if use_sample_data or data_path is None:
        df = generate_sample_data(n_samples=300000)
    else:
        loader = DataLoader_OHLC(config)
        df = loader.load_data(data_path)
        df = loader.preprocess(df)

    # Feature engineering
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.add_all_features(df)

    # Target generation
    target_generator = TargetGenerator(config)
    df = target_generator.create_classification_target(df)

    # Clean data
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Model factory
    def model_factory(input_size):
        return create_model(config.model_type, input_size, config, num_classes=3)

    # Run walk-forward validation
    validator = WalkForwardValidator(config)
    results = validator.run_walk_forward(df, feature_engineer.feature_names, model_factory)

    # Backtest on all predictions
    backtester = Backtester(config)
    backtest_results = backtester.run_backtest(
        df.iloc[-len(results['predictions']):],
        results['predictions'],
        results['targets']
    )

    # Visualizations
    Visualizer.plot_confusion_matrix(
        results['confusion_matrix'],
        save_path=os.path.join(config.results_dir, 'wf_confusion_matrix.png')
    )

    backtester.plot_results(
        save_path=os.path.join(config.results_dir, 'wf_backtest_results.png')
    )

    return results, backtest_results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Configuration
    config = TradingConfig(
        # Use local paths for non-Kaggle environment
        checkpoint_dir="./checkpoints",
        results_dir="./results",

        # Model settings
        model_type="transformer",  # Options: "lstm", "gru", "transformer"
        hidden_size=128,
        num_layers=3,
        num_heads=8,
        dropout=0.2,

        # Training settings
        batch_size=256,
        learning_rate=1e-3,
        num_epochs=30,
        early_stopping_patience=7,

        # Feature settings
        lookback_window=60,
        prediction_horizon=10,
        buy_threshold=0.05,
        sell_threshold=-0.05,

        # Backtesting
        spread_pips=0.20,
        initial_capital=10000.0
    )

    # Run pipeline
    # For simple train/val/test split:
    model, results, backtest_results = run_pipeline(config, use_sample_data=True)

    # For walk-forward validation (more robust but slower):
    # results, backtest_results = run_walk_forward_pipeline(config, use_sample_data=True)
