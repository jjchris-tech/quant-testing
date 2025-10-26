"""
Backtesting engine with transaction costs
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import xgboost as xgb
from pathlib import Path

from .metrics import (
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    calculate_calmar_ratio,
    calculate_trade_statistics,
    calculate_omega_ratio
)


def backtest_strategy(predictions, returns, fees, thresholds=None):
    """
    Simulate trading with transaction costs

    Args:
        predictions: Model predictions (continuous values)
        returns: Actual returns
        fees: Dict with 'maker', 'taker', 'slippage'
        thresholds: Dict with 'long' and 'short' thresholds

    Returns:
        Dict with equity curve and metrics
    """
    # Default thresholds
    if thresholds is None:
        thresholds = {
            'long': 0.0001,
            'short': -0.0001
        }

    # Convert predictions to positions (-1, 0, 1)
    positions = pd.Series(0, index=predictions.index)
    positions[predictions > thresholds['long']] = 1  # Long
    positions[predictions < thresholds['short']] = -1  # Short

    # Calculate when position changes (trigger trades)
    position_changes = positions.diff().abs()

    # Calculate gross returns (returns * position from previous period)
    # Shift positions to avoid lookahead bias
    gross_returns = positions.shift(1).fillna(0) * returns

    # Calculate transaction costs
    # For simplicity, use taker fee (aggressive orders)
    total_fee = fees['taker'] + fees['slippage']
    transaction_costs = position_changes * total_fee

    # Net returns after costs
    net_returns = gross_returns - transaction_costs

    # Equity curve (cumulative returns)
    equity_curve = (1 + net_returns).cumprod()

    # Calculate metrics
    sharpe = calculate_sharpe_ratio(net_returns)
    sortino = calculate_sortino_ratio(net_returns)
    max_dd = calculate_max_drawdown(equity_curve)
    calmar = calculate_calmar_ratio(net_returns, equity_curve)
    omega = calculate_omega_ratio(net_returns)

    total_return = equity_curve.iloc[-1] - 1 if len(equity_curve) > 0 else 0.0
    annual_return = net_returns.mean() * 365.25 * 24 if len(net_returns) > 0 else 0.0

    # Trade statistics
    trade_stats = calculate_trade_statistics(positions, net_returns)

    # Position statistics
    long_periods = (positions == 1).sum()
    short_periods = (positions == -1).sum()
    neutral_periods = (positions == 0).sum()

    total_periods = len(positions)
    long_pct = long_periods / total_periods if total_periods > 0 else 0.0
    short_pct = short_periods / total_periods if total_periods > 0 else 0.0
    neutral_pct = neutral_periods / total_periods if total_periods > 0 else 0.0

    results = {
        # Curves
        'equity_curve': equity_curve,
        'net_returns': net_returns,
        'gross_returns': gross_returns,
        'positions': positions,

        # Risk-adjusted returns
        'sharpe_ratio': sharpe,
        'sortino_ratio': sortino,
        'calmar_ratio': calmar,
        'omega_ratio': omega,

        # Return metrics
        'total_return': total_return,
        'annual_return': annual_return,
        'max_drawdown': max_dd,

        # Trade statistics
        **trade_stats,

        # Position statistics
        'long_periods': long_periods,
        'short_periods': short_periods,
        'neutral_periods': neutral_periods,
        'long_pct': long_pct,
        'short_pct': short_pct,
        'neutral_pct': neutral_pct,

        # Cost analysis
        'total_transaction_costs': transaction_costs.sum(),
        'avg_transaction_cost': transaction_costs.mean(),
    }

    return results


def evaluate_model(model, test_data, config, model_type='sklearn'):
    """
    Full evaluation pipeline for a trained model

    Args:
        model: Trained model
        test_data: Test DataFrame with features and target
        config: Configuration dict or object
        model_type: 'sklearn', 'xgboost', or 'pytorch'

    Returns:
        dict: Evaluation results
    """
    # Prepare data
    exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
    feature_cols = [col for col in test_data.columns if col not in exclude_cols]

    X_test = test_data[feature_cols]
    y_test = test_data['target']

    # Get predictions based on model type
    if model_type == 'sklearn':
        predictions = model.predict(X_test.values)

    elif model_type == 'xgboost':
        dtest = xgb.DMatrix(X_test.values, feature_names=feature_cols)
        predictions = model.predict(dtest)

    elif model_type == 'pytorch':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_test.values.astype(np.float32)).to(device)
            predictions = model(X_tensor).cpu().numpy()

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    predictions = pd.Series(predictions, index=test_data.index)

    # Get fees from config
    if isinstance(config, dict):
        fees = {
            'maker': config['costs']['maker_fee'],
            'taker': config['costs']['taker_fee'],
            'slippage': config['costs']['slippage']
        }
        thresholds = {
            'long': config['strategy']['long_threshold'],
            'short': config['strategy']['short_threshold']
        }
    else:
        fees = {
            'maker': config.costs.maker_fee,
            'taker': config.costs.taker_fee,
            'slippage': config.costs.slippage
        }
        thresholds = {
            'long': config.strategy.long_threshold,
            'short': config.strategy.short_threshold
        }

    # Backtest
    results = backtest_strategy(predictions, y_test, fees, thresholds)

    # Add prediction accuracy metrics
    results['mse'] = mean_squared_error(y_test, predictions)
    results['mae'] = mean_absolute_error(y_test, predictions)
    results['rmse'] = np.sqrt(results['mse'])

    # Direction accuracy (did we predict the sign correctly?)
    actual_direction = (y_test > 0).astype(int)
    pred_direction = (predictions > 0).astype(int)
    results['direction_accuracy'] = (actual_direction == pred_direction).mean()

    # Correlation between predictions and actual
    results['prediction_correlation'] = predictions.corr(y_test)

    return results


def compare_models(results_dict):
    """
    Compare multiple models and rank them

    Args:
        results_dict: Dict of {model_name: results}

    Returns:
        DataFrame: Comparison table
    """
    comparison_data = []

    for model_name, results in results_dict.items():
        comparison_data.append({
            'Model': model_name,
            'Sharpe': results['sharpe_ratio'],
            'Sortino': results['sortino_ratio'],
            'Calmar': results['calmar_ratio'],
            'Total Return': results['total_return'],
            'Annual Return': results['annual_return'],
            'Max DD': results['max_drawdown'],
            'Win Rate': results['win_rate'],
            'Profit Factor': results['profit_factor'],
            'Num Trades': results['num_trades'],
            'Direction Acc': results['direction_accuracy'],
            'Pred Corr': results['prediction_correlation'],
            'MSE': results['mse'],
        })

    comparison_df = pd.DataFrame(comparison_data)

    # Rank by Sharpe ratio
    comparison_df = comparison_df.sort_values('Sharpe', ascending=False)

    return comparison_df


if __name__ == "__main__":
    # Test backtesting
    test_predictions = pd.Series(np.random.randn(1000) * 0.001, index=pd.date_range('2024-01-01', periods=1000, freq='h'))
    test_returns = pd.Series(np.random.randn(1000) * 0.01, index=test_predictions.index)
    test_fees = {'maker': 0.0001, 'taker': 0.0003, 'slippage': 0.0002}

    results = backtest_strategy(test_predictions, test_returns, test_fees)

    print("Testing backtesting module...")
    print(f"Sharpe Ratio: {results['sharpe_ratio']:.3f}")
    print(f"Total Return: {results['total_return']:.2%}")
    print(f"Max Drawdown: {results['max_drawdown']:.2%}")
    print(f"Win Rate: {results['win_rate']:.2%}")
    print("Backtesting module loaded successfully")
