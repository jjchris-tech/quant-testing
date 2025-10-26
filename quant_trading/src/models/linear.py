"""
Linear regression models (Ridge, Lasso)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
from pathlib import Path


def train_ridge(train_df, val_df, config):
    """
    Train Ridge regression with L2 regularization

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        config: Configuration dict or object

    Returns:
        tuple: (best_model, best_alpha, validation_results)
    """
    print("\n" + "="*80)
    print("TRAINING RIDGE REGRESSION")
    print("="*80)

    # Prepare data
    exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]

    X_train = train_df[feature_cols].values
    y_train = train_df['target'].values
    X_val = val_df[feature_cols].values
    y_val = val_df['target'].values

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  X_val: {X_val.shape}")
    print(f"  y_val: {y_val.shape}")

    # Get alpha values from config
    if isinstance(config, dict):
        alphas = config['model']['ridge_alphas']
    else:
        alphas = config.model.ridge_alphas

    print(f"\nTesting {len(alphas)} alpha values: {alphas}")

    best_alpha = None
    best_val_mse = float('inf')
    best_model = None
    results = []

    for alpha in alphas:
        # Train model
        model = Ridge(alpha=alpha, random_state=42)
        model.fit(X_train, y_train)

        # Predictions
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        # Metrics
        train_mse = mean_squared_error(y_train, train_pred)
        val_mse = mean_squared_error(y_val, val_pred)
        train_mae = mean_absolute_error(y_train, train_pred)
        val_mae = mean_absolute_error(y_val, val_pred)

        results.append({
            'alpha': alpha,
            'train_mse': train_mse,
            'val_mse': val_mse,
            'train_mae': train_mae,
            'val_mae': val_mae,
        })

        print(f"  Alpha {alpha:7.2f}: Train MSE={train_mse:.6f}, Val MSE={val_mse:.6f}, Val MAE={val_mae:.6f}")

        # Track best model
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_alpha = alpha
            best_model = model

    print(f"\n✓ Best alpha: {best_alpha} (Val MSE: {best_val_mse:.6f})")

    # Feature importance (coefficients)
    coef_df = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': best_model.coef_
    })
    coef_df['abs_coef'] = abs(coef_df['coefficient'])
    coef_df = coef_df.sort_values('abs_coef', ascending=False)

    print(f"\nTop 10 features by coefficient magnitude:")
    for i, row in coef_df.head(10).iterrows():
        print(f"  {row['feature']:30s}: {row['coefficient']:10.6f}")

    # Save model
    if isinstance(config, dict):
        models_dir = config['output']['models_dir']
    else:
        models_dir = config.output.models_dir

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    model_file = models_path / "ridge_model.pkl"
    joblib.dump(best_model, model_file)
    print(f"\nModel saved to {model_file}")

    # Save feature importance
    coef_file = models_path / "ridge_coefficients.csv"
    coef_df.to_csv(coef_file, index=False)
    print(f"Coefficients saved to {coef_file}")

    print("="*80)

    return best_model, best_alpha, results


if __name__ == "__main__":
    import yaml

    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # This would be called after data splitting and normalization
    print("Ridge regression model module loaded successfully")
