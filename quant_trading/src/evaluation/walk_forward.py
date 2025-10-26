"""
Walk-forward validation module
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from pathlib import Path

from ..models.ensemble import train_xgboost
from .backtesting import backtest_strategy
from .metrics import calculate_sharpe_ratio


def walk_forward_validation(features_df, config, model_trainer=train_xgboost):
    """
    Walk-forward validation: train on rolling window, test on next period

    Args:
        features_df: Full dataset with features and target
        config: Configuration dict or object
        model_trainer: Function to train model (default: train_xgboost)

    Returns:
        list: Results for each period
    """
    print("\n" + "="*80)
    print("WALK-FORWARD VALIDATION")
    print("="*80)

    # Get walk-forward params
    if isinstance(config, dict):
        wf_config = config['walk_forward']
        window_size_months = wf_config['window_size_months']
        step_months = wf_config['step_months']
    else:
        wf_config = config.walk_forward
        window_size_months = wf_config.window_size_months
        step_months = wf_config.step_months

    # Convert months to hours (approximate)
    window_size = window_size_months * 30 * 24
    step_size = step_months * 30 * 24

    print(f"\nWalk-Forward Configuration:")
    print(f"  Training window: {window_size_months} months ({window_size} hours)")
    print(f"  Step size: {step_months} months ({step_size} hours)")

    results_list = []
    start_idx = 0

    period_num = 0

    while start_idx + window_size + step_size <= len(features_df):
        period_num += 1

        train_end = start_idx + window_size
        test_end = min(train_end + step_size, len(features_df))

        # Split data
        train_data = features_df.iloc[start_idx:train_end].copy()
        test_data = features_df.iloc[train_end:test_end].copy()

        # Use last 20% of training data as validation
        val_size = int(len(train_data) * 0.2)
        val_data = train_data.iloc[-val_size:].copy()
        train_only = train_data.iloc[:-val_size].copy()

        print(f"\n--- Period {period_num} ---")
        print(f"  Train: {train_data.index[0]} to {train_data.index[-1]} ({len(train_data)} samples)")
        print(f"  Test:  {test_data.index[0]} to {test_data.index[-1]} ({len(test_data)} samples)")

        # Normalize features
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
        feature_cols = [col for col in train_data.columns if col not in exclude_cols]

        scaler = StandardScaler()
        scaler.fit(train_only[feature_cols])

        train_data[feature_cols] = scaler.transform(train_data[feature_cols])
        val_data[feature_cols] = scaler.transform(val_data[feature_cols])
        test_data[feature_cols] = scaler.transform(test_data[feature_cols])

        # Train model
        try:
            model, _ = model_trainer(train_only, val_data, config)

            # Evaluate on test period
            from .backtesting import evaluate_model

            results = evaluate_model(model, test_data, config, 'xgboost')
            results['period'] = period_num
            results['period_start'] = str(test_data.index[0])
            results['period_end'] = str(test_data.index[-1])
            results['train_start'] = str(train_data.index[0])
            results['train_end'] = str(train_data.index[-1])

            results_list.append(results)

            print(f"  Results: Sharpe={results['sharpe_ratio']:.3f}, Return={results['total_return']:.2%}, MaxDD={results['max_drawdown']:.2%}")

        except Exception as e:
            print(f"  Error in period {period_num}: {e}")
            continue

        # Move to next window
        start_idx += step_size

    print(f"\n✓ Walk-forward validation completed: {len(results_list)} periods")

    return results_list


def analyze_walk_forward_consistency(wf_results):
    """
    Check if performance is consistent across periods

    Args:
        wf_results: List of walk-forward results

    Returns:
        dict: Consistency analysis
    """
    print("\n" + "="*80)
    print("WALK-FORWARD CONSISTENCY ANALYSIS")
    print("="*80)

    if len(wf_results) == 0:
        print("No results to analyze")
        return {}

    sharpes = [r['sharpe_ratio'] for r in wf_results]
    returns = [r['total_return'] for r in wf_results]
    max_dds = [r['max_drawdown'] for r in wf_results]
    win_rates = [r['win_rate'] for r in wf_results]

    analysis = {
        # Sharpe statistics
        'mean_sharpe': np.mean(sharpes),
        'std_sharpe': np.std(sharpes),
        'min_sharpe': np.min(sharpes),
        'max_sharpe': np.max(sharpes),
        'median_sharpe': np.median(sharpes),

        # Performance consistency
        'positive_periods': sum(s > 0 for s in sharpes),
        'total_periods': len(sharpes),
        'positive_pct': sum(s > 0 for s in sharpes) / len(sharpes) if len(sharpes) > 0 else 0,

        # Sharpe consistency (lower is better)
        'sharpe_consistency': np.std(sharpes) / (abs(np.mean(sharpes)) + 1e-8),

        # Return statistics
        'mean_return': np.mean(returns),
        'std_return': np.std(returns),
        'total_compound_return': np.prod([1 + r for r in returns]) - 1,

        # Drawdown statistics
        'worst_drawdown': np.min(max_dds),
        'mean_drawdown': np.mean(max_dds),

        # Win rate statistics
        'mean_win_rate': np.mean(win_rates),
        'std_win_rate': np.std(win_rates),
    }

    print(f"\nSharpe Ratio Statistics:")
    print(f"  Mean:     {analysis['mean_sharpe']:8.3f}")
    print(f"  Median:   {analysis['median_sharpe']:8.3f}")
    print(f"  Std Dev:  {analysis['std_sharpe']:8.3f}")
    print(f"  Min:      {analysis['min_sharpe']:8.3f}")
    print(f"  Max:      {analysis['max_sharpe']:8.3f}")

    print(f"\nConsistency Metrics:")
    print(f"  Positive periods:      {analysis['positive_periods']}/{analysis['total_periods']} ({analysis['positive_pct']:.1%})")
    print(f"  Sharpe consistency:    {analysis['sharpe_consistency']:8.3f} (lower is better)")

    print(f"\nReturn Statistics:")
    print(f"  Mean period return:    {analysis['mean_return']:8.2%}")
    print(f"  Total compound return: {analysis['total_compound_return']:8.2%}")

    print(f"\nDrawdown Statistics:")
    print(f"  Worst drawdown:        {analysis['worst_drawdown']:8.2%}")
    print(f"  Mean drawdown:         {analysis['mean_drawdown']:8.2%}")

    print(f"\nWin Rate Statistics:")
    print(f"  Mean win rate:         {analysis['mean_win_rate']:8.2%}")

    # Overall assessment
    print(f"\nOverall Assessment:")
    if analysis['mean_sharpe'] > 1.5 and analysis['positive_pct'] > 0.7:
        print("  ✓ EXCELLENT: Strong and consistent performance")
    elif analysis['mean_sharpe'] > 1.0 and analysis['positive_pct'] > 0.6:
        print("  ✓ GOOD: Decent performance with reasonable consistency")
    elif analysis['mean_sharpe'] > 0.5 and analysis['positive_pct'] > 0.5:
        print("  ~ MODERATE: Mixed results, needs improvement")
    else:
        print("  ✗ POOR: Inconsistent or negative performance")

    print("="*80)

    return analysis


def plot_walk_forward_results(wf_results, output_path='outputs/walk_forward_analysis.png'):
    """
    Plot rolling performance metrics over time

    Args:
        wf_results: List of walk-forward results
        output_path: Output file path
    """
    if len(wf_results) == 0:
        print("No results to plot")
        return

    periods = [r['period'] for r in wf_results]
    sharpes = [r['sharpe_ratio'] for r in wf_results]
    returns = [r['total_return'] for r in wf_results]
    max_dds = [r['max_drawdown'] for r in wf_results]
    win_rates = [r['win_rate'] for r in wf_results]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Sharpe over time
    axes[0, 0].plot(periods, sharpes, marker='o', linewidth=2, markersize=8, color='steelblue')
    axes[0, 0].axhline(0, color='black', linestyle='--', alpha=0.5)
    axes[0, 0].axhline(np.mean(sharpes), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(sharpes):.2f}')
    axes[0, 0].fill_between(periods, sharpes, 0, alpha=0.3, color='steelblue')
    axes[0, 0].set_ylabel('Sharpe Ratio', fontsize=12)
    axes[0, 0].set_title('Walk-Forward Sharpe Ratio Over Time', fontsize=13, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlabel('Period', fontsize=12)

    # 2. Returns over time
    colors = ['green' if r > 0 else 'red' for r in returns]
    axes[0, 1].bar(periods, returns, alpha=0.7, color=colors, edgecolor='black')
    axes[0, 1].axhline(0, color='black', linestyle='-', linewidth=1)
    axes[0, 1].axhline(np.mean(returns), color='blue', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(returns):.2%}')
    axes[0, 1].set_ylabel('Period Return', fontsize=12)
    axes[0, 1].set_title('Walk-Forward Returns by Period', fontsize=13, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    axes[0, 1].set_xlabel('Period', fontsize=12)

    # 3. Max drawdown over time
    axes[1, 0].bar(periods, max_dds, alpha=0.7, color='darkred', edgecolor='black')
    axes[1, 0].axhline(np.mean(max_dds), color='blue', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(max_dds):.2%}')
    axes[1, 0].set_ylabel('Max Drawdown', fontsize=12)
    axes[1, 0].set_title('Walk-Forward Max Drawdown by Period', fontsize=13, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    axes[1, 0].set_xlabel('Period', fontsize=12)

    # 4. Win rate over time
    axes[1, 1].plot(periods, win_rates, marker='s', linewidth=2, markersize=8, color='green')
    axes[1, 1].axhline(0.5, color='black', linestyle='--', alpha=0.5, label='50% (random)')
    axes[1, 1].axhline(np.mean(win_rates), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(win_rates):.2%}')
    axes[1, 1].fill_between(periods, win_rates, 0.5, alpha=0.3, color='green')
    axes[1, 1].set_ylabel('Win Rate', fontsize=12)
    axes[1, 1].set_title('Walk-Forward Win Rate Over Time', fontsize=13, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlabel('Period', fontsize=12)
    axes[1, 1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nWalk-forward analysis plot saved to {output_path}")
    plt.close()


if __name__ == "__main__":
    import yaml

    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    print("Walk-forward validation module loaded successfully")
