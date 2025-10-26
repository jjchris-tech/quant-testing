"""
Time-series data splitting module
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path


def split_timeseries(df, config):
    """
    Split data temporally (no shuffling!)

    Args:
        df: DataFrame with features and target
        config: Configuration dict or object

    Returns:
        tuple: (train_df, val_df, test_df, split_info)
    """
    print("\n" + "="*80)
    print("TIME-SERIES DATA SPLITTING")
    print("="*80)

    # Handle both dict and object config
    if isinstance(config, dict):
        model_config = config['model']
    else:
        model_config = config.model

    # Calculate split indices
    n = len(df)
    train_end = int(n * model_config['train_ratio'])
    val_end = int(n * (model_config['train_ratio'] + model_config['validation_ratio']))

    # Split data (temporal, no shuffling)
    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    # Create split info
    split_info = {
        'total_samples': n,
        'train_start': str(df.index[0]),
        'train_end': str(df.index[train_end-1]),
        'val_start': str(df.index[train_end]),
        'val_end': str(df.index[val_end-1]),
        'test_start': str(df.index[val_end]),
        'test_end': str(df.index[-1]),
        'train_size': len(train),
        'val_size': len(val),
        'test_size': len(test),
        'train_ratio': len(train) / n,
        'val_ratio': len(val) / n,
        'test_ratio': len(test) / n,
    }

    print(f"\nSplit Summary:")
    print(f"  Total samples: {n:,}")
    print(f"\n  Training Set:")
    print(f"    Size: {split_info['train_size']:,} ({split_info['train_ratio']:.1%})")
    print(f"    Period: {split_info['train_start']} to {split_info['train_end']}")
    print(f"\n  Validation Set:")
    print(f"    Size: {split_info['val_size']:,} ({split_info['val_ratio']:.1%})")
    print(f"    Period: {split_info['val_start']} to {split_info['val_end']}")
    print(f"\n  Test Set:")
    print(f"    Size: {split_info['test_size']:,} ({split_info['test_ratio']:.1%})")
    print(f"    Period: {split_info['test_start']} to {split_info['test_end']}")

    # Verify no data leakage
    assert train.index.max() < val.index.min(), "Data leakage: train overlaps with val!"
    assert val.index.max() < test.index.min(), "Data leakage: val overlaps with test!"

    print("\n  ✓ No data leakage detected (temporal ordering verified)")

    # Target statistics by split
    print(f"\nTarget Statistics:")
    print(f"  Train - Mean: {train['target'].mean():.6f}, Std: {train['target'].std():.6f}")
    print(f"  Val   - Mean: {val['target'].mean():.6f}, Std: {val['target'].std():.6f}")
    print(f"  Test  - Mean: {test['target'].mean():.6f}, Std: {test['target'].std():.6f}")

    # Save split info
    if isinstance(config, dict):
        processed_dir = config['data']['processed_dir']
    else:
        processed_dir = config.data.processed_dir

    split_info_file = Path(processed_dir) / "split_info.json"
    with open(split_info_file, 'w') as f:
        json.dump(split_info, f, indent=2)
    print(f"\nSplit info saved to {split_info_file}")

    print("="*80)

    return train, val, test, split_info


if __name__ == "__main__":
    import yaml

    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Load features
    features_file = Path(config['data']['processed_dir']) / "features.parquet"
    features = pd.read_parquet(features_file)

    print(f"Loaded features: {features.shape}")

    # Split data
    train, val, test, split_info = split_timeseries(features, config)

    print(f"\nTrain shape: {train.shape}")
    print(f"Val shape: {val.shape}")
    print(f"Test shape: {test.shape}")
