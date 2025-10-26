"""
Visualization module for trading results
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 7)
plt.rcParams['font.size'] = 10


def plot_equity_curves(results_dict, output_path='outputs/equity_curves.png'):
    """
    Plot equity curves for multiple models

    Args:
        results_dict: Dict of {model_name: results}
        output_path: Output file path
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    for model_name, results in results_dict.items():
        equity = results['equity_curve']
        ax.plot(equity.index, equity.values, label=model_name, linewidth=2, alpha=0.8)

    # Add horizontal line at 1.0
    ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.3)

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Equity (1.0 = starting capital)', fontsize=12)
    ax.set_title('Equity Curves - All Models', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Equity curves saved to {output_path}")
    plt.close()


def plot_drawdowns(results_dict, output_path='outputs/drawdowns.png'):
    """
    Plot drawdown curves for multiple models

    Args:
        results_dict: Dict of {model_name: results}
        output_path: Output file path
    """
    n_models = len(results_dict)
    fig, axes = plt.subplots(n_models, 1, figsize=(14, 4*n_models), squeeze=False)

    for idx, (model_name, results) in enumerate(results_dict.items()):
        ax = axes[idx, 0]
        equity = results['equity_curve']
        running_max = equity.expanding().max()
        drawdown = (equity - running_max) / running_max

        ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
        ax.plot(drawdown.index, drawdown.values, color='darkred', linewidth=2)
        ax.set_ylabel('Drawdown', fontsize=11)
        ax.set_title(f'{model_name} - Max DD: {results["max_drawdown"]:.2%}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)

    axes[-1, 0].set_xlabel('Date', fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Drawdowns saved to {output_path}")
    plt.close()


def plot_returns_distribution(results_dict, output_path='outputs/returns_distribution.png'):
    """
    Plot distribution of returns for multiple models

    Args:
        results_dict: Dict of {model_name: results}
        output_path: Output file path
    """
    n_models = len(results_dict)
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows), squeeze=False)
    axes = axes.flatten()

    for idx, (model_name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        returns = results['net_returns']

        # Histogram
        ax.hist(returns, bins=50, alpha=0.7, edgecolor='black', color='steelblue')

        # Mean line
        ax.axvline(returns.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {returns.mean():.6f}')

        # Median line
        ax.axvline(returns.median(), color='green', linestyle='--', linewidth=2,
                   label=f'Median: {returns.median():.6f}')

        # Zero line
        ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)

        ax.set_xlabel('Return', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{model_name} - Returns Distribution', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Returns distribution saved to {output_path}")
    plt.close()


def plot_rolling_sharpe(results_dict, window=720, output_path='outputs/rolling_sharpe.png'):
    """
    Plot rolling Sharpe ratio

    Args:
        results_dict: Dict of {model_name: results}
        window: Rolling window size (default 720 = 30 days for hourly)
        output_path: Output file path
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    for model_name, results in results_dict.items():
        returns = results['net_returns']

        # Calculate rolling Sharpe
        rolling_mean = returns.rolling(window).mean()
        rolling_std = returns.rolling(window).std()
        rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(365.25 * 24)

        ax.plot(rolling_sharpe.index, rolling_sharpe.values, label=model_name, linewidth=2, alpha=0.8)

    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax.axhline(y=1, color='green', linestyle='--', alpha=0.3, label='Sharpe = 1')
    ax.axhline(y=2, color='blue', linestyle='--', alpha=0.3, label='Sharpe = 2')

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel(f'Rolling Sharpe Ratio ({window}h window)', fontsize=12)
    ax.set_title('Rolling Sharpe Ratio Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Rolling Sharpe saved to {output_path}")
    plt.close()


def plot_predictions_vs_actual(predictions, actual, model_name, output_path='outputs/predictions_vs_actual.png'):
    """
    Plot predictions vs actual returns

    Args:
        predictions: Series of predictions
        actual: Series of actual returns
        model_name: Name of the model
        output_path: Output file path
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Scatter plot
    axes[0, 0].scatter(actual, predictions, alpha=0.5, s=10)
    axes[0, 0].plot([actual.min(), actual.max()], [actual.min(), actual.max()],
                     'r--', linewidth=2, label='Perfect prediction')
    axes[0, 0].set_xlabel('Actual Returns', fontsize=11)
    axes[0, 0].set_ylabel('Predicted Returns', fontsize=11)
    axes[0, 0].set_title('Predictions vs Actual', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Time series
    sample_size = min(500, len(predictions))
    sample_idx = predictions.index[-sample_size:]
    axes[0, 1].plot(sample_idx, actual.loc[sample_idx], label='Actual', alpha=0.7, linewidth=1)
    axes[0, 1].plot(sample_idx, predictions.loc[sample_idx], label='Predicted', alpha=0.7, linewidth=1)
    axes[0, 1].set_xlabel('Date', fontsize=11)
    axes[0, 1].set_ylabel('Returns', fontsize=11)
    axes[0, 1].set_title(f'Time Series (Last {sample_size} periods)', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Residuals
    residuals = actual - predictions
    axes[1, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black', color='coral')
    axes[1, 0].axvline(0, color='black', linestyle='--', linewidth=2)
    axes[1, 0].set_xlabel('Residuals (Actual - Predicted)', fontsize=11)
    axes[1, 0].set_ylabel('Frequency', fontsize=11)
    axes[1, 0].set_title('Residuals Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q Plot (Normality Test)', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f'{model_name} - Prediction Analysis', fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Predictions vs actual saved to {output_path}")
    plt.close()


def create_performance_report(results_dict, output_path='outputs/performance_report.txt'):
    """
    Create text report with all metrics

    Args:
        results_dict: Dict of {model_name: results}
        output_path: Output file path
    """
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("QUANTITATIVE TRADING STRATEGY - PERFORMANCE REPORT\n")
        f.write("=" * 80 + "\n\n")

        for model_name, results in results_dict.items():
            f.write(f"\n{model_name.upper()}\n")
            f.write("-" * 80 + "\n")

            f.write("\nRisk-Adjusted Returns:\n")
            f.write(f"  Sharpe Ratio:          {results['sharpe_ratio']:8.3f}\n")
            f.write(f"  Sortino Ratio:         {results['sortino_ratio']:8.3f}\n")
            f.write(f"  Calmar Ratio:          {results['calmar_ratio']:8.3f}\n")
            f.write(f"  Omega Ratio:           {results['omega_ratio']:8.3f}\n")

            f.write("\nReturn Metrics:\n")
            f.write(f"  Total Return:          {results['total_return']:8.2%}\n")
            f.write(f"  Annual Return:         {results['annual_return']:8.2%}\n")
            f.write(f"  Max Drawdown:          {results['max_drawdown']:8.2%}\n")

            f.write("\nTrade Statistics:\n")
            f.write(f"  Number of Trades:      {results['num_trades']:8d}\n")
            f.write(f"  Win Rate:              {results['win_rate']:8.2%}\n")
            f.write(f"  Profit Factor:         {results['profit_factor']:8.3f}\n")
            f.write(f"  Expected Value:        {results['expected_value']:8.6f}\n")
            f.write(f"  Avg Win:               {results['avg_win']:8.6f}\n")
            f.write(f"  Avg Loss:              {results['avg_loss']:8.6f}\n")
            f.write(f"  Largest Win:           {results['largest_win']:8.6f}\n")
            f.write(f"  Largest Loss:          {results['largest_loss']:8.6f}\n")

            f.write("\nPosition Statistics:\n")
            f.write(f"  Long Periods:          {results['long_periods']:8d} ({results['long_pct']:6.2%})\n")
            f.write(f"  Short Periods:         {results['short_periods']:8d} ({results['short_pct']:6.2%})\n")
            f.write(f"  Neutral Periods:       {results['neutral_periods']:8d} ({results['neutral_pct']:6.2%})\n")

            f.write("\nCost Analysis:\n")
            f.write(f"  Total Txn Costs:       {results['total_transaction_costs']:8.6f}\n")
            f.write(f"  Avg Txn Cost:          {results['avg_transaction_cost']:8.6f}\n")

            f.write("\nPrediction Accuracy:\n")
            f.write(f"  MSE:                   {results['mse']:8.6f}\n")
            f.write(f"  MAE:                   {results['mae']:8.6f}\n")
            f.write(f"  RMSE:                  {results['rmse']:8.6f}\n")
            f.write(f"  Direction Accuracy:    {results['direction_accuracy']:8.2%}\n")
            f.write(f"  Prediction Corr:       {results['prediction_correlation']:8.4f}\n")

            f.write("\n")

    print(f"Performance report saved to {output_path}")


def create_all_visualizations(results_dict, config):
    """
    Create all visualizations at once

    Args:
        results_dict: Dict of {model_name: results}
        config: Configuration dict or object
    """
    # Get output directory
    if isinstance(config, dict):
        output_dir = config['output']['outputs_dir']
    else:
        output_dir = config.output.outputs_dir

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)

    # Create plots
    plot_equity_curves(results_dict, output_path / 'equity_curves.png')
    plot_drawdowns(results_dict, output_path / 'drawdowns.png')
    plot_returns_distribution(results_dict, output_path / 'returns_distribution.png')
    plot_rolling_sharpe(results_dict, output_path=output_path / 'rolling_sharpe.png')

    # Create performance report
    create_performance_report(results_dict, output_path / 'performance_report.txt')

    print("=" * 80)


if __name__ == "__main__":
    # Test visualization
    test_returns = pd.Series(
        np.random.randn(1000) * 0.01,
        index=pd.date_range('2024-01-01', periods=1000, freq='h')
    )
    test_equity = (1 + test_returns).cumprod()

    test_results = {
        'Test Model': {
            'equity_curve': test_equity,
            'net_returns': test_returns,
            'sharpe_ratio': 1.5,
            'sortino_ratio': 2.0,
            'max_drawdown': -0.15,
            'total_return': 0.25,
        }
    }

    print("Visualization module loaded successfully")
