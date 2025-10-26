#!/usr/bin/env python3
"""
Quantitative Trading Strategy - Main Pipeline
Complete end-to-end implementation for BTC/USDT trading
"""
import yaml
import warnings
from pathlib import Path
import sys

# Suppress warnings
warnings.filterwarnings('ignore')

# Import all modules
from src.data.download import download_data
from src.features.engineering import engineer_features, normalize_features
from src.data.split import split_timeseries
from src.models.linear import train_ridge
from src.models.ensemble import train_xgboost
from src.models.neural import train_neural_net
from src.evaluation.backtesting import evaluate_model, compare_models
from src.evaluation.visualization import create_all_visualizations
from src.evaluation.metrics import test_sharpe_significance


def main():
    """Main pipeline execution"""
    print("\n" + "="*80)
    print("QUANTITATIVE TRADING STRATEGY - FULL PIPELINE")
    print("Bitcoin (BTC/USDT) - 1 Hour Timeframe")
    print("="*80)

    # ========================================================================
    # 1. LOAD CONFIGURATION
    # ========================================================================
    print("\n[1/8] Loading configuration...")
    config_file = Path('config.yaml')

    if not config_file.exists():
        print(f"ERROR: Config file not found at {config_file}")
        sys.exit(1)

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    print(f"✓ Configuration loaded")
    print(f"  Symbol: {config['data']['symbol']}")
    print(f"  Timeframe: {config['data']['timeframe']}")
    print(f"  Period: {config['data']['start_date']} to {config['data']['end_date']}")

    # ========================================================================
    # 2. DATA DOWNLOAD
    # ========================================================================
    print("\n[2/8] Downloading data...")
    try:
        raw_data = download_data(config)
        print(f"✓ Downloaded {len(raw_data):,} records")
    except Exception as e:
        print(f"ERROR downloading data: {e}")
        print("Please check your internet connection and Binance API access")
        sys.exit(1)

    # ========================================================================
    # 3. FEATURE ENGINEERING
    # ========================================================================
    print("\n[3/8] Engineering features...")
    try:
        features = engineer_features(raw_data, config)
        print(f"✓ Created {len(features.columns) - 1} features")
        print(f"✓ Final dataset: {len(features):,} samples")
    except Exception as e:
        print(f"ERROR in feature engineering: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ========================================================================
    # 4. DATA SPLITTING
    # ========================================================================
    print("\n[4/8] Splitting data...")
    try:
        train, val, test, split_info = split_timeseries(features, config)
        print(f"✓ Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")
    except Exception as e:
        print(f"ERROR in data splitting: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ========================================================================
    # 5. FEATURE NORMALIZATION
    # ========================================================================
    print("\n[5/8] Normalizing features...")
    try:
        train, val, test, scaler = normalize_features(train, val, test, config)
        print(f"✓ Features normalized and scaler saved")
    except Exception as e:
        print(f"ERROR in normalization: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ========================================================================
    # 6. MODEL TRAINING
    # ========================================================================
    print("\n[6/8] Training models...")
    results = {}

    # 6.1 Ridge Regression
    print("\n  [6.1] Training Ridge Regression...")
    try:
        ridge_model, best_alpha, ridge_results = train_ridge(train, val, config)
        print(f"    ✓ Ridge trained (best alpha: {best_alpha})")
    except Exception as e:
        print(f"    ERROR: {e}")
        ridge_model = None

    # 6.2 XGBoost
    print("\n  [6.2] Training XGBoost...")
    try:
        xgb_model, xgb_importance = train_xgboost(train, val, config)
        print(f"    ✓ XGBoost trained")
    except Exception as e:
        print(f"    ERROR: {e}")
        import traceback
        traceback.print_exc()
        xgb_model = None

    # 6.3 Neural Network
    print("\n  [6.3] Training Neural Network...")
    try:
        nn_model, nn_history = train_neural_net(train, val, config)
        print(f"    ✓ Neural Network trained")
    except Exception as e:
        print(f"    ERROR: {e}")
        import traceback
        traceback.print_exc()
        nn_model = None

    # ========================================================================
    # 7. EVALUATION ON TEST SET
    # ========================================================================
    print("\n[7/8] Evaluating models on test set...")

    if ridge_model is not None:
        try:
            results['Ridge'] = evaluate_model(ridge_model, test, config, 'sklearn')
            print(f"  Ridge Regression:")
            print(f"    Sharpe:  {results['Ridge']['sharpe_ratio']:7.3f}")
            print(f"    Return:  {results['Ridge']['total_return']:7.2%}")
            print(f"    Max DD:  {results['Ridge']['max_drawdown']:7.2%}")
            print(f"    Win Rate: {results['Ridge']['win_rate']:6.2%}")
        except Exception as e:
            print(f"  ERROR evaluating Ridge: {e}")

    if xgb_model is not None:
        try:
            results['XGBoost'] = evaluate_model(xgb_model, test, config, 'xgboost')
            print(f"  XGBoost:")
            print(f"    Sharpe:  {results['XGBoost']['sharpe_ratio']:7.3f}")
            print(f"    Return:  {results['XGBoost']['total_return']:7.2%}")
            print(f"    Max DD:  {results['XGBoost']['max_drawdown']:7.2%}")
            print(f"    Win Rate: {results['XGBoost']['win_rate']:6.2%}")
        except Exception as e:
            print(f"  ERROR evaluating XGBoost: {e}")

    if nn_model is not None:
        try:
            results['NeuralNet'] = evaluate_model(nn_model, test, config, 'pytorch')
            print(f"  Neural Network:")
            print(f"    Sharpe:  {results['NeuralNet']['sharpe_ratio']:7.3f}")
            print(f"    Return:  {results['NeuralNet']['total_return']:7.2%}")
            print(f"    Max DD:  {results['NeuralNet']['max_drawdown']:7.2%}")
            print(f"    Win Rate: {results['NeuralNet']['win_rate']:6.2%}")
        except Exception as e:
            print(f"  ERROR evaluating Neural Net: {e}")

    if len(results) == 0:
        print("\nERROR: No models were successfully trained and evaluated!")
        sys.exit(1)

    # Statistical significance testing
    print("\n  Statistical Significance Testing:")
    for name, result in results.items():
        try:
            sig_test = test_sharpe_significance(result['net_returns'])
            significance = "✓ Significant" if sig_test['significant'] else "✗ Not significant"
            print(f"    {name:12s}: Sharpe={sig_test['sharpe']:6.3f}, p={sig_test['p_value']:.4f} ({significance})")
        except Exception as e:
            print(f"    ERROR testing {name}: {e}")

    # ========================================================================
    # 8. VISUALIZATIONS & REPORTING
    # ========================================================================
    print("\n[8/8] Creating visualizations and reports...")
    try:
        create_all_visualizations(results, config)
        print("  ✓ All visualizations created")
        print("  ✓ Performance report generated")
    except Exception as e:
        print(f"  ERROR creating visualizations: {e}")
        import traceback
        traceback.print_exc()

    # Model comparison
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    try:
        comparison = compare_models(results)
        print(comparison.to_string(index=False))
    except Exception as e:
        print(f"ERROR in model comparison: {e}")

    # Best model
    best_model_name = max(results.items(), key=lambda x: x[1]['sharpe_ratio'])[0]
    best_sharpe = results[best_model_name]['sharpe_ratio']

    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    print(f"\n✓ Best Model: {best_model_name}")
    print(f"  Sharpe Ratio: {best_sharpe:.3f}")
    print(f"  Total Return: {results[best_model_name]['total_return']:.2%}")
    print(f"  Max Drawdown: {results[best_model_name]['max_drawdown']:.2%}")

    print(f"\n✓ Results saved to:")
    print(f"  - Models: {config['output']['models_dir']}/")
    print(f"  - Outputs: {config['output']['outputs_dir']}/")

    # Final recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)

    if best_sharpe > 2.0:
        print("✓ EXCELLENT: Very strong risk-adjusted returns")
        print("  → Consider paper trading to validate in live conditions")
    elif best_sharpe > 1.5:
        print("✓ GOOD: Strong performance")
        print("  → Review walk-forward validation before proceeding to paper trading")
    elif best_sharpe > 1.0:
        print("~ MODERATE: Decent performance but room for improvement")
        print("  → Consider feature engineering improvements or hyperparameter tuning")
    elif best_sharpe > 0.5:
        print("~ WEAK: Below target performance")
        print("  → Significant improvements needed before live trading")
    else:
        print("✗ POOR: Strategy not profitable on risk-adjusted basis")
        print("  → Review strategy design and feature engineering")

    print("\nNext Steps:")
    print("  1. Review performance report: outputs/performance_report.txt")
    print("  2. Analyze visualizations in outputs/ directory")
    print("  3. Run walk-forward validation (uncomment in code)")
    print("  4. If Sharpe > 1.5, proceed to paper trading")
    print("\n" + "="*80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
