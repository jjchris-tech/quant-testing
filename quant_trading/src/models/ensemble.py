"""
Ensemble models (XGBoost, LightGBM)
"""
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
from pathlib import Path


def train_xgboost(train_df, val_df, config):
    """
    Train XGBoost with early stopping

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        config: Configuration dict or object

    Returns:
        tuple: (model, feature_importance_df)
    """
    print("\n" + "="*80)
    print("TRAINING XGBOOST")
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

    # Get XGBoost params from config
    if isinstance(config, dict):
        xgb_config = config['model']['xgb_params']
        random_seed = config['model']['random_seed']
    else:
        xgb_config = config.model.xgb_params
        random_seed = config.model.random_seed

    # Prepare parameters
    params = {
        'objective': xgb_config['objective'],
        'learning_rate': xgb_config['learning_rate'],
        'max_depth': xgb_config['max_depth'],
        'subsample': xgb_config['subsample'],
        'colsample_bytree': xgb_config['colsample_bytree'],
        'min_child_weight': xgb_config['min_child_weight'],
        'gamma': xgb_config['gamma'],
        'random_state': random_seed,
        'verbosity': 1,
    }

    print(f"\nXGBoost parameters:")
    for key, value in params.items():
        print(f"  {key}: {value}")

    # Create DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)

    # Training with early stopping
    evals = [(dtrain, 'train'), (dval, 'val')]

    print(f"\nTraining with early stopping...")
    print(f"  Max rounds: {xgb_config['n_estimators']}")
    print(f"  Early stopping rounds: {xgb_config['early_stopping_rounds']}")

    evals_result = {}
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=xgb_config['n_estimators'],
        evals=evals,
        early_stopping_rounds=xgb_config['early_stopping_rounds'],
        evals_result=evals_result,
        verbose_eval=50
    )

    print(f"\n✓ Training completed")
    print(f"  Best iteration: {model.best_iteration}")
    print(f"  Best score: {model.best_score:.6f}")

    # Feature importance
    importance_dict = model.get_score(importance_type='gain')
    importance_df = pd.DataFrame({
        'feature': list(importance_dict.keys()),
        'importance': list(importance_dict.values())
    })
    importance_df = importance_df.sort_values('importance', ascending=False)

    print(f"\nTop 10 features by importance (gain):")
    for i, row in importance_df.head(10).iterrows():
        print(f"  {row['feature']:30s}: {row['importance']:10.2f}")

    # Save model
    if isinstance(config, dict):
        models_dir = config['output']['models_dir']
    else:
        models_dir = config.output.models_dir

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    model_file = models_path / "xgboost_model.json"
    model.save_model(model_file)
    print(f"\nModel saved to {model_file}")

    # Save feature importance
    importance_file = models_path / "xgboost_importance.csv"
    importance_df.to_csv(importance_file, index=False)
    print(f"Feature importance saved to {importance_file}")

    # Save training history
    history_df = pd.DataFrame({
        'iteration': range(len(evals_result['train']['rmse'])),
        'train_rmse': evals_result['train']['rmse'],
        'val_rmse': evals_result['val']['rmse']
    })
    history_file = models_path / "xgboost_history.csv"
    history_df.to_csv(history_file, index=False)
    print(f"Training history saved to {history_file}")

    print("="*80)

    return model, importance_df


if __name__ == "__main__":
    import yaml

    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    print("XGBoost model module loaded successfully")
