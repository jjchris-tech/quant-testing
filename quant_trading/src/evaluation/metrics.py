"""
Performance metrics for trading strategies
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats


def calculate_sharpe_ratio(returns, annualization_factor=365.25*24, risk_free_rate=0.0):
    """
    Calculate annualized Sharpe ratio

    Args:
        returns: Series or array of returns
        annualization_factor: 365.25*24 for hourly data, 252 for daily
        risk_free_rate: Annual risk-free rate (default 0)

    Returns:
        float: Sharpe ratio
    """
    if len(returns) == 0:
        return 0.0

    mean_return = returns.mean()
    std_return = returns.std()

    if std_return == 0 or np.isnan(std_return):
        return 0.0

    # Annualized Sharpe
    sharpe = (mean_return * annualization_factor - risk_free_rate) / (std_return * np.sqrt(annualization_factor))

    return sharpe


def calculate_sortino_ratio(returns, annualization_factor=365.25*24, risk_free_rate=0.0):
    """
    Sortino ratio: uses only downside deviation

    Args:
        returns: Series or array of returns
        annualization_factor: 365.25*24 for hourly data
        risk_free_rate: Annual risk-free rate

    Returns:
        float: Sortino ratio
    """
    if len(returns) == 0:
        return 0.0

    mean_return = returns.mean()
    downside_returns = returns[returns < 0]

    if len(downside_returns) == 0:
        return float('inf') if mean_return > 0 else 0.0

    downside_std = downside_returns.std()

    if downside_std == 0 or np.isnan(downside_std):
        return 0.0

    # Annualized Sortino
    sortino = (mean_return * annualization_factor - risk_free_rate) / (downside_std * np.sqrt(annualization_factor))

    return sortino


def calculate_max_drawdown(equity_curve):
    """
    Calculate maximum drawdown from equity curve

    Args:
        equity_curve: Series or array of cumulative returns (equity)

    Returns:
        float: Maximum drawdown (negative value)
    """
    if len(equity_curve) == 0:
        return 0.0

    running_max = pd.Series(equity_curve).expanding().max()
    drawdown = (equity_curve - running_max) / running_max
    max_dd = drawdown.min()

    return max_dd


def calculate_calmar_ratio(returns, equity_curve, annualization_factor=365.25*24):
    """
    Calmar ratio: annualized return / max drawdown

    Args:
        returns: Series of returns
        equity_curve: Series of cumulative equity
        annualization_factor: Annualization factor

    Returns:
        float: Calmar ratio
    """
    if len(returns) == 0:
        return 0.0

    annual_return = returns.mean() * annualization_factor
    max_dd = abs(calculate_max_drawdown(equity_curve))

    if max_dd == 0:
        return float('inf') if annual_return > 0 else 0.0

    calmar = annual_return / max_dd

    return calmar


def calculate_trade_statistics(positions, returns):
    """
    Calculate win rate, profit factor, expected value

    Args:
        positions: Series of positions (-1, 0, 1)
        returns: Series of returns

    Returns:
        dict: Trade statistics
    """
    # Only count trades when position changes
    position_changes = positions.diff().abs() > 0
    trade_returns = returns[position_changes]

    if len(trade_returns) == 0:
        return {
            'num_trades': 0,
            'win_rate': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'profit_factor': 0.0,
            'expected_value': 0.0,
            'largest_win': 0.0,
            'largest_loss': 0.0,
        }

    wins = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns < 0]

    win_rate = len(wins) / len(trade_returns) if len(trade_returns) > 0 else 0.0
    avg_win = wins.mean() if len(wins) > 0 else 0.0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.0

    total_wins = wins.sum() if len(wins) > 0 else 0.0
    total_losses = abs(losses.sum()) if len(losses) > 0 else 0.0

    profit_factor = total_wins / total_losses if total_losses > 0 else (float('inf') if total_wins > 0 else 0.0)

    expected_value = win_rate * avg_win - (1 - win_rate) * avg_loss

    largest_win = wins.max() if len(wins) > 0 else 0.0
    largest_loss = abs(losses.min()) if len(losses) > 0 else 0.0

    return {
        'num_trades': len(trade_returns),
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'expected_value': expected_value,
        'largest_win': largest_win,
        'largest_loss': largest_loss,
    }


def test_sharpe_significance(returns, annualization_factor=365.25*24):
    """
    Test if Sharpe ratio is significantly different from zero

    Args:
        returns: Series of returns
        annualization_factor: Annualization factor

    Returns:
        dict: Statistical test results
    """
    sharpe = calculate_sharpe_ratio(returns, annualization_factor)
    n = len(returns)

    if n == 0:
        return {
            'sharpe': 0.0,
            'z_statistic': 0.0,
            'p_value': 1.0,
            'significant': False,
            'ci_95': (0.0, 0.0)
        }

    # Standard error of Sharpe ratio
    sharpe_se = np.sqrt((1 + 0.5 * sharpe**2) / n)

    # Z-statistic
    z_stat = sharpe / sharpe_se if sharpe_se > 0 else 0.0

    # P-value (two-tailed)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Confidence interval (95%)
    ci_lower = sharpe - 1.96 * sharpe_se
    ci_upper = sharpe + 1.96 * sharpe_se

    return {
        'sharpe': sharpe,
        'z_statistic': z_stat,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'ci_95': (ci_lower, ci_upper)
    }


def permutation_test(predictions, actual_returns, fees, n_permutations=1000):
    """
    Test if model predictions are better than random

    Args:
        predictions: Series of model predictions
        actual_returns: Series of actual returns
        fees: Dict with transaction costs
        n_permutations: Number of random permutations

    Returns:
        dict: Permutation test results
    """
    from .backtesting import backtest_strategy

    # Actual Sharpe
    actual_results = backtest_strategy(predictions, actual_returns, fees)
    actual_sharpe = actual_results['sharpe_ratio']

    # Permutation test: shuffle predictions
    random_sharpes = []
    for _ in range(n_permutations):
        shuffled_pred = predictions.sample(frac=1, replace=False).values
        shuffled_pred = pd.Series(shuffled_pred, index=predictions.index)

        random_results = backtest_strategy(shuffled_pred, actual_returns, fees)
        random_sharpe = random_results['sharpe_ratio']
        random_sharpes.append(random_sharpe)

    # P-value: proportion of random Sharpes >= actual
    p_value = (np.array(random_sharpes) >= actual_sharpe).mean()

    return {
        'actual_sharpe': actual_sharpe,
        'random_sharpes': random_sharpes,
        'mean_random_sharpe': np.mean(random_sharpes),
        'p_value': p_value,
        'significant': p_value < 0.05
    }


def calculate_information_ratio(returns, benchmark_returns, annualization_factor=365.25*24):
    """
    Information ratio: excess return / tracking error

    Args:
        returns: Strategy returns
        benchmark_returns: Benchmark returns
        annualization_factor: Annualization factor

    Returns:
        float: Information ratio
    """
    excess_returns = returns - benchmark_returns
    mean_excess = excess_returns.mean()
    std_excess = excess_returns.std()

    if std_excess == 0 or np.isnan(std_excess):
        return 0.0

    ir = (mean_excess / std_excess) * np.sqrt(annualization_factor)

    return ir


def calculate_omega_ratio(returns, threshold=0.0):
    """
    Omega ratio: probability weighted ratio of gains to losses

    Args:
        returns: Series of returns
        threshold: Minimum acceptable return (default 0)

    Returns:
        float: Omega ratio
    """
    returns_above = returns[returns > threshold] - threshold
    returns_below = threshold - returns[returns < threshold]

    gains = returns_above.sum() if len(returns_above) > 0 else 0.0
    losses = returns_below.sum() if len(returns_below) > 0 else 0.0

    if losses == 0:
        return float('inf') if gains > 0 else 1.0

    omega = gains / losses

    return omega


if __name__ == "__main__":
    # Test metrics
    test_returns = np.random.randn(1000) * 0.01
    test_equity = (1 + pd.Series(test_returns)).cumprod()

    print("Testing metrics module...")
    print(f"Sharpe Ratio: {calculate_sharpe_ratio(test_returns):.3f}")
    print(f"Sortino Ratio: {calculate_sortino_ratio(test_returns):.3f}")
    print(f"Max Drawdown: {calculate_max_drawdown(test_equity):.3%}")
    print(f"Calmar Ratio: {calculate_calmar_ratio(test_returns, test_equity):.3f}")
    print("Metrics module loaded successfully")
