"""
Feature engineering module for creating ML features from OHLCV data
"""
import pandas as pd
import numpy as np
from ta.trend import MACD, EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path


def create_price_features(df, config):
    """
    Create price-based features

    Args:
        df: DataFrame with OHLCV data
        config: Configuration dict or object

    Returns:
        DataFrame with price features added
    """
    print("Creating price features...")
    features_df = df.copy()

    # Handle both dict and object config
    if isinstance(config, dict):
        feat_config = config['features']
    else:
        feat_config = config.features

    # 1. Returns
    features_df['log_return'] = np.log(features_df['close'] / features_df['close'].shift(1))
    features_df['simple_return'] = features_df['close'].pct_change()

    # 2. Price lags
    for lag in feat_config['price_lags']:
        features_df[f'close_lag_{lag}'] = features_df['close'].shift(lag)
        features_df[f'return_lag_{lag}'] = features_df['log_return'].shift(lag)

    # 3. Rolling statistics
    window = feat_config['volatility_window']

    # Rolling volatility (std of returns)
    features_df['rolling_volatility'] = features_df['log_return'].rolling(window).std()

    # Rolling mean price
    features_df['rolling_mean'] = features_df['close'].rolling(window).mean()

    # Price momentum
    features_df['price_momentum_24h'] = (features_df['close'] - features_df['close'].shift(24)) / features_df['close'].shift(24)

    # 4. High-Low features
    features_df['high_low_range'] = (features_df['high'] - features_df['low']) / features_df['close']
    features_df['close_position'] = (features_df['close'] - features_df['low']) / (features_df['high'] - features_df['low'] + 1e-10)

    # 5. Price vs moving average
    features_df['price_vs_ma'] = (features_df['close'] - features_df['rolling_mean']) / features_df['rolling_mean']

    # 6. Rolling max/min
    features_df['rolling_max'] = features_df['close'].rolling(window).max()
    features_df['rolling_min'] = features_df['close'].rolling(window).min()
    features_df['price_vs_max'] = (features_df['close'] - features_df['rolling_max']) / features_df['rolling_max']
    features_df['price_vs_min'] = (features_df['close'] - features_df['rolling_min']) / features_df['rolling_min']

    print(f"  Added {len([c for c in features_df.columns if c not in df.columns])} price features")

    return features_df


def create_volume_features(df, config):
    """
    Create volume-based features

    Args:
        df: DataFrame with OHLCV data and price features
        config: Configuration dict or object

    Returns:
        DataFrame with volume features added
    """
    print("Creating volume features...")
    features_df = df.copy()

    # Handle both dict and object config
    if isinstance(config, dict):
        feat_config = config['features']
    else:
        feat_config = config.features

    window = feat_config['volume_window']

    # 1. Volume change
    features_df['volume_change'] = features_df['volume'].pct_change()

    # 2. Volume rolling statistics
    features_df['volume_ma'] = features_df['volume'].rolling(window).mean()
    features_df['volume_std'] = features_df['volume'].rolling(window).std()

    # 3. Relative volume
    features_df['relative_volume'] = features_df['volume'] / (features_df['volume_ma'] + 1e-10)

    # 4. Volume momentum
    features_df['volume_momentum_24h'] = (features_df['volume'] - features_df['volume'].shift(24)) / (features_df['volume'].shift(24) + 1e-10)

    # 5. Volume trend
    features_df['volume_trend'] = features_df['volume'].rolling(window).apply(
        lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) == window else np.nan
    )

    # 6. Price-volume correlation
    features_df['price_volume_corr'] = features_df['close'].rolling(window).corr(features_df['volume'])

    print(f"  Added {len([c for c in features_df.columns if c not in df.columns])} volume features")

    return features_df


def create_technical_indicators(df, config):
    """
    Create technical indicator features using ta library

    Args:
        df: DataFrame with OHLCV data
        config: Configuration dict or object

    Returns:
        DataFrame with technical indicators added
    """
    print("Creating technical indicators...")
    features_df = df.copy()

    # Handle both dict and object config
    if isinstance(config, dict):
        feat_config = config['features']
    else:
        feat_config = config.features

    # 1. RSI (Relative Strength Index)
    rsi_indicator = RSIIndicator(close=features_df['close'], window=feat_config['rsi_period'])
    features_df['rsi'] = rsi_indicator.rsi()
    features_df['rsi_normalized'] = (features_df['rsi'] - 50) / 50  # Normalize to [-1, 1]

    # 2. MACD (Moving Average Convergence Divergence)
    macd = MACD(
        close=features_df['close'],
        window_fast=feat_config['macd_fast'],
        window_slow=feat_config['macd_slow'],
        window_sign=feat_config['macd_signal']
    )
    features_df['macd'] = macd.macd()
    features_df['macd_signal'] = macd.macd_signal()
    features_df['macd_diff'] = macd.macd_diff()

    # 3. Bollinger Bands
    bb = BollingerBands(
        close=features_df['close'],
        window=feat_config['bb_period'],
        window_dev=feat_config['bb_std']
    )
    features_df['bb_high'] = bb.bollinger_hband()
    features_df['bb_low'] = bb.bollinger_lband()
    features_df['bb_mid'] = bb.bollinger_mavg()
    features_df['bb_width'] = (features_df['bb_high'] - features_df['bb_low']) / features_df['bb_mid']
    features_df['bb_position'] = (features_df['close'] - features_df['bb_low']) / (features_df['bb_high'] - features_df['bb_low'] + 1e-10)

    # 4. ATR (Average True Range)
    atr = AverageTrueRange(
        high=features_df['high'],
        low=features_df['low'],
        close=features_df['close'],
        window=feat_config['atr_period']
    )
    features_df['atr'] = atr.average_true_range()
    features_df['atr_percent'] = features_df['atr'] / features_df['close']

    # 5. OBV (On Balance Volume)
    obv = OnBalanceVolumeIndicator(close=features_df['close'], volume=features_df['volume'])
    features_df['obv'] = obv.on_balance_volume()
    features_df['obv_change'] = features_df['obv'].pct_change()

    # 6. EMA (Exponential Moving Average) - multiple periods
    for period in [12, 26, 50]:
        ema = EMAIndicator(close=features_df['close'], window=period)
        features_df[f'ema_{period}'] = ema.ema_indicator()
        features_df[f'price_vs_ema_{period}'] = (features_df['close'] - features_df[f'ema_{period}']) / features_df[f'ema_{period}']

    print(f"  Added {len([c for c in features_df.columns if c not in df.columns])} technical indicators")

    return features_df


def create_time_features(df):
    """
    Create time-based features

    Args:
        df: DataFrame with datetime index

    Returns:
        DataFrame with time features added
    """
    print("Creating time features...")
    features_df = df.copy()

    # Extract hour and day of week
    features_df['hour'] = features_df.index.hour
    features_df['day_of_week'] = features_df.index.dayofweek

    # Cyclical encoding for hour (0-23)
    features_df['hour_sin'] = np.sin(2 * np.pi * features_df['hour'] / 24)
    features_df['hour_cos'] = np.cos(2 * np.pi * features_df['hour'] / 24)

    # Cyclical encoding for day of week (0-6)
    features_df['day_sin'] = np.sin(2 * np.pi * features_df['day_of_week'] / 7)
    features_df['day_cos'] = np.cos(2 * np.pi * features_df['day_of_week'] / 7)

    # Weekend indicator
    features_df['is_weekend'] = (features_df['day_of_week'] >= 5).astype(int)

    # Drop the raw hour and day_of_week columns
    features_df.drop(['hour', 'day_of_week'], axis=1, inplace=True)

    print(f"  Added 6 time-based features")

    return features_df


def create_target(df):
    """
    Create target variable (next period return)

    Args:
        df: DataFrame with close prices

    Returns:
        DataFrame with target variable added
    """
    print("Creating target variable...")
    features_df = df.copy()

    # Target: next period log return
    features_df['target'] = np.log(features_df['close'].shift(-1) / features_df['close'])

    print("  Added target variable: next period log return")

    return features_df


def engineer_features(raw_data, config):
    """
    Complete feature engineering pipeline

    Args:
        raw_data: DataFrame with raw OHLCV data
        config: Configuration dict or object

    Returns:
        DataFrame with all features and target
    """
    print("\n" + "="*80)
    print("FEATURE ENGINEERING PIPELINE")
    print("="*80)

    # Create all features
    df = create_price_features(raw_data, config)
    df = create_volume_features(df, config)
    df = create_technical_indicators(df, config)
    df = create_time_features(df)
    df = create_target(df)

    # Drop rows with NaN values
    initial_rows = len(df)
    df.dropna(inplace=True)
    rows_dropped = initial_rows - len(df)

    print(f"\nData cleaning:")
    print(f"  Initial rows: {initial_rows}")
    print(f"  Rows dropped (NaN): {rows_dropped}")
    print(f"  Final rows: {len(df)}")
    print(f"  Total features: {len(df.columns) - 1}")  # -1 for target

    # Save feature names
    feature_cols = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 'volume', 'target']]
    print(f"  ML features: {len(feature_cols)}")

    # Feature correlation analysis
    print("\nFeature correlation analysis...")
    correlations = df[feature_cols].corr()

    # Find highly correlated features (>0.95)
    high_corr_pairs = []
    for i in range(len(correlations.columns)):
        for j in range(i+1, len(correlations.columns)):
            if abs(correlations.iloc[i, j]) > 0.95:
                high_corr_pairs.append((
                    correlations.columns[i],
                    correlations.columns[j],
                    correlations.iloc[i, j]
                ))

    if len(high_corr_pairs) > 0:
        print(f"  Found {len(high_corr_pairs)} highly correlated feature pairs (>0.95):")
        for feat1, feat2, corr in high_corr_pairs[:5]:  # Show first 5
            print(f"    {feat1} <-> {feat2}: {corr:.3f}")
        if len(high_corr_pairs) > 5:
            print(f"    ... and {len(high_corr_pairs) - 5} more")
    else:
        print("  No highly correlated feature pairs found")

    # Feature statistics
    print("\nFeature statistics:")
    print(f"  Mean absolute correlation with target: {abs(df[feature_cols].corrwith(df['target'])).mean():.4f}")
    print(f"  Max correlation with target: {abs(df[feature_cols].corrwith(df['target'])).max():.4f}")

    # Save to processed directory
    if isinstance(config, dict):
        processed_dir = config['data']['processed_dir']
    else:
        processed_dir = config.data.processed_dir

    processed_path = Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)

    processed_file = processed_path / "features.parquet"
    df.to_parquet(processed_file)
    print(f"\nFeatures saved to {processed_file}")

    # Save feature names
    feature_names_file = processed_path / "feature_names.txt"
    with open(feature_names_file, 'w') as f:
        for feat in feature_cols:
            f.write(f"{feat}\n")
    print(f"Feature names saved to {feature_names_file}")

    print("="*80)

    return df


def normalize_features(train_df, val_df, test_df, config):
    """
    Normalize features using StandardScaler fitted on training set only

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame
        config: Configuration dict or object

    Returns:
        tuple: (normalized_train, normalized_val, normalized_test, scaler)
    """
    print("\n" + "="*80)
    print("FEATURE NORMALIZATION")
    print("="*80)

    # Get feature columns (exclude target and OHLCV)
    exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]

    print(f"Normalizing {len(feature_cols)} features...")

    # Initialize scaler
    scaler = StandardScaler()

    # Fit on training set only
    scaler.fit(train_df[feature_cols])

    # Transform all sets
    train_normalized = train_df.copy()
    val_normalized = val_df.copy()
    test_normalized = test_df.copy()

    train_normalized[feature_cols] = scaler.transform(train_df[feature_cols])
    val_normalized[feature_cols] = scaler.transform(val_df[feature_cols])
    test_normalized[feature_cols] = scaler.transform(test_df[feature_cols])

    # Check for inf or nan values
    train_inf = np.isinf(train_normalized[feature_cols]).sum().sum()
    train_nan = np.isnan(train_normalized[feature_cols]).sum().sum()

    print(f"\nData quality after normalization:")
    print(f"  Inf values in train: {train_inf}")
    print(f"  NaN values in train: {train_nan}")

    if train_inf > 0 or train_nan > 0:
        print("  WARNING: Found inf/nan values after normalization!")
        # Replace inf with large values and fill nan
        for df in [train_normalized, val_normalized, test_normalized]:
            df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
            df[feature_cols] = df[feature_cols].fillna(0)

    # Save scaler
    if isinstance(config, dict):
        models_dir = config['output']['models_dir']
    else:
        models_dir = config.output.models_dir

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    scaler_file = models_path / "scaler.pkl"
    joblib.dump(scaler, scaler_file)
    print(f"\nScaler saved to {scaler_file}")

    # Print normalization statistics
    print(f"\nNormalization statistics (train set):")
    print(f"  Mean: {train_normalized[feature_cols].mean().mean():.6f}")
    print(f"  Std: {train_normalized[feature_cols].std().mean():.6f}")

    print("="*80)

    return train_normalized, val_normalized, test_normalized, scaler


if __name__ == "__main__":
    import yaml

    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Load raw data
    raw_file = Path(config['data']['raw_dir']) / f"{config['data']['symbol'].replace('/', '_')}_raw.parquet"
    raw_data = pd.read_parquet(raw_file)

    print(f"Loaded raw data: {raw_data.shape}")

    # Engineer features
    features = engineer_features(raw_data, config)

    print(f"\nFinal feature set shape: {features.shape}")
    print(f"\nFeature columns:")
    for col in features.columns:
        print(f"  {col}")
