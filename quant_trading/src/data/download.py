"""
Data download module for fetching OHLCV data from Binance
"""
import ccxt
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import time
from tqdm import tqdm
import yaml


def download_ohlcv(exchange, symbol, timeframe, start_date, end_date, cache_dir):
    """
    Download OHLCV data from exchange with caching

    Args:
        exchange: ccxt exchange object
        symbol: Trading pair (e.g., 'BTC/USDT')
        timeframe: Timeframe (e.g., '1h')
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        cache_dir: Directory to cache data

    Returns:
        pandas.DataFrame with OHLCV data
    """
    # Create cache directory
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    # Generate cache filename
    cache_file = cache_path / f"{symbol.replace('/', '_')}_{timeframe}_{start_date}_{end_date}.parquet"

    # Check if cached data exists
    if cache_file.exists():
        print(f"Loading cached data from {cache_file}")
        df = pd.read_parquet(cache_file)
        print(f"Loaded {len(df)} records from cache")
        return df

    # Convert dates to timestamps
    start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
    end_ts = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)

    # Determine timeframe in milliseconds
    timeframe_ms = {
        '1m': 60 * 1000,
        '5m': 5 * 60 * 1000,
        '15m': 15 * 60 * 1000,
        '1h': 60 * 60 * 1000,
        '4h': 4 * 60 * 60 * 1000,
        '1d': 24 * 60 * 60 * 1000,
    }[timeframe]

    # Calculate number of candles needed
    total_candles = (end_ts - start_ts) // timeframe_ms

    print(f"Downloading {symbol} {timeframe} data from {start_date} to {end_date}")
    print(f"Estimated candles: {total_candles}")

    all_ohlcv = []
    current_ts = start_ts

    # ccxt limit per request (typically 500-1000)
    limit = 1000

    # Progress bar
    pbar = tqdm(total=total_candles, desc="Downloading")

    while current_ts < end_ts:
        try:
            # Fetch OHLCV data
            ohlcv = exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=current_ts,
                limit=limit
            )

            if len(ohlcv) == 0:
                print(f"\nNo more data available at {datetime.fromtimestamp(current_ts/1000)}")
                break

            all_ohlcv.extend(ohlcv)
            pbar.update(len(ohlcv))

            # Update current timestamp
            current_ts = ohlcv[-1][0] + timeframe_ms

            # Rate limiting
            time.sleep(exchange.rateLimit / 1000)

            # Break if we've passed the end date
            if current_ts >= end_ts:
                break

        except ccxt.NetworkError as e:
            print(f"\nNetwork error: {e}. Retrying in 5 seconds...")
            time.sleep(5)
        except ccxt.ExchangeError as e:
            print(f"\nExchange error: {e}. Retrying in 5 seconds...")
            time.sleep(5)
        except Exception as e:
            print(f"\nUnexpected error: {e}")
            raise

    pbar.close()

    # Convert to DataFrame
    df = pd.DataFrame(
        all_ohlcv,
        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
    )

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)

    # Remove duplicates
    df = df[~df.index.duplicated(keep='first')]

    # Sort by timestamp
    df.sort_index(inplace=True)

    # Filter to exact date range
    df = df[(df.index >= start_date) & (df.index < end_date)]

    print(f"\nDownloaded {len(df)} records")

    # Save to cache
    df.to_parquet(cache_file)
    print(f"Cached data saved to {cache_file}")

    return df


def validate_data(df, timeframe='1h'):
    """
    Validate OHLCV data quality

    Args:
        df: DataFrame with OHLCV data
        timeframe: Expected timeframe

    Returns:
        dict with validation metrics
    """
    print("\n" + "="*80)
    print("DATA VALIDATION REPORT")
    print("="*80)

    metrics = {}

    # 1. Basic stats
    metrics['total_records'] = len(df)
    metrics['start_date'] = df.index.min()
    metrics['end_date'] = df.index.max()
    metrics['date_range_days'] = (df.index.max() - df.index.min()).days

    print(f"\nBasic Statistics:")
    print(f"  Total records: {metrics['total_records']:,}")
    print(f"  Start date: {metrics['start_date']}")
    print(f"  End date: {metrics['end_date']}")
    print(f"  Date range: {metrics['date_range_days']} days")

    # 2. Check for missing timestamps
    expected_freq = {
        '1m': '1min',
        '5m': '5min',
        '15m': '15min',
        '1h': '1h',
        '4h': '4h',
        '1d': '1D'
    }[timeframe]

    expected_range = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=expected_freq
    )

    missing_timestamps = expected_range.difference(df.index)
    metrics['missing_count'] = len(missing_timestamps)
    metrics['completeness'] = (1 - len(missing_timestamps) / len(expected_range)) * 100

    print(f"\nData Completeness:")
    print(f"  Expected records: {len(expected_range):,}")
    print(f"  Missing records: {metrics['missing_count']:,}")
    print(f"  Completeness: {metrics['completeness']:.2f}%")

    if len(missing_timestamps) > 0 and len(missing_timestamps) <= 10:
        print(f"  Missing timestamps: {missing_timestamps.tolist()}")
    elif len(missing_timestamps) > 10:
        print(f"  First 10 missing: {missing_timestamps[:10].tolist()}")

    # 3. Check for outliers (>5 sigma price moves)
    returns = df['close'].pct_change()
    mean_return = returns.mean()
    std_return = returns.std()

    outliers = returns[abs(returns - mean_return) > 5 * std_return]
    metrics['outlier_count'] = len(outliers)
    metrics['outlier_pct'] = (len(outliers) / len(df)) * 100

    print(f"\nOutlier Analysis (>5 sigma):")
    print(f"  Outliers: {metrics['outlier_count']}")
    print(f"  Outlier %: {metrics['outlier_pct']:.4f}%")

    if len(outliers) > 0 and len(outliers) <= 5:
        print(f"  Outlier values: {outliers.tolist()}")

    # 4. Check for negative values
    negative_prices = df[(df['open'] <= 0) | (df['high'] <= 0) |
                         (df['low'] <= 0) | (df['close'] <= 0)]
    negative_volumes = df[df['volume'] < 0]

    metrics['negative_prices'] = len(negative_prices)
    metrics['negative_volumes'] = len(negative_volumes)

    print(f"\nData Integrity:")
    print(f"  Negative prices: {metrics['negative_prices']}")
    print(f"  Negative volumes: {metrics['negative_volumes']}")

    # 5. OHLC consistency
    ohlc_errors = df[(df['high'] < df['low']) |
                     (df['high'] < df['open']) |
                     (df['high'] < df['close']) |
                     (df['low'] > df['open']) |
                     (df['low'] > df['close'])]

    metrics['ohlc_errors'] = len(ohlc_errors)

    print(f"  OHLC inconsistencies: {metrics['ohlc_errors']}")

    # 6. Price statistics
    print(f"\nPrice Statistics:")
    print(f"  Min close: ${df['close'].min():,.2f}")
    print(f"  Max close: ${df['close'].max():,.2f}")
    print(f"  Mean close: ${df['close'].mean():,.2f}")
    print(f"  Std close: ${df['close'].std():,.2f}")

    # 7. Volume statistics
    print(f"\nVolume Statistics:")
    print(f"  Min volume: {df['volume'].min():,.2f}")
    print(f"  Max volume: {df['volume'].max():,.2f}")
    print(f"  Mean volume: {df['volume'].mean():,.2f}")
    print(f"  Zero volume periods: {(df['volume'] == 0).sum()}")

    # 8. Overall quality score
    quality_score = 100
    quality_score -= (100 - metrics['completeness'])  # Penalty for missing data
    quality_score -= min(metrics['outlier_pct'] * 10, 10)  # Penalty for outliers
    quality_score -= min(metrics['negative_prices'] / len(df) * 100, 10)  # Penalty for negative prices
    quality_score -= min(metrics['ohlc_errors'] / len(df) * 100, 10)  # Penalty for OHLC errors

    metrics['quality_score'] = max(0, quality_score)

    print(f"\nOverall Quality Score: {metrics['quality_score']:.2f}/100")

    print("="*80)

    return metrics


def download_data(config):
    """
    Main function to download and validate data based on config

    Args:
        config: Configuration dict or object

    Returns:
        pandas.DataFrame with validated OHLCV data
    """
    # Handle both dict and object config
    if isinstance(config, dict):
        data_config = config['data']
    else:
        data_config = config.data

    # Initialize exchange
    exchange = ccxt.binance({
        'enableRateLimit': True,
    })

    # Download data
    df = download_ohlcv(
        exchange=exchange,
        symbol=data_config['symbol'],
        timeframe=data_config['timeframe'],
        start_date=data_config['start_date'],
        end_date=data_config['end_date'],
        cache_dir=data_config['cache_dir']
    )

    # Validate data
    metrics = validate_data(df, data_config['timeframe'])

    # Save to raw directory
    raw_dir = Path(data_config['raw_dir'])
    raw_dir.mkdir(parents=True, exist_ok=True)

    raw_file = raw_dir / f"{data_config['symbol'].replace('/', '_')}_raw.parquet"
    df.to_parquet(raw_file)
    print(f"\nRaw data saved to {raw_file}")

    # Save validation metrics
    import json
    metrics_file = raw_dir / f"{data_config['symbol'].replace('/', '_')}_metrics.json"

    # Convert datetime objects to strings for JSON serialization
    metrics_serializable = metrics.copy()
    for key, value in metrics_serializable.items():
        if isinstance(value, (pd.Timestamp, datetime)):
            metrics_serializable[key] = str(value)

    with open(metrics_file, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
    print(f"Validation metrics saved to {metrics_file}")

    return df


if __name__ == "__main__":
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Download data
    data = download_data(config)
    print(f"\nData shape: {data.shape}")
    print(f"\nFirst few rows:")
    print(data.head())
    print(f"\nLast few rows:")
    print(data.tail())
