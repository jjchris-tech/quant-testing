# Quantitative Trading Strategy - BTC/USDT

A complete machine learning-based quantitative trading system for Bitcoin (BTC/USDT) using hourly data from Binance.

## Overview

This project implements a comprehensive quantitative trading pipeline that:
- Downloads historical cryptocurrency data from Binance
- Engineers 40+ technical features from raw OHLCV data
- Trains multiple ML models (Ridge, XGBoost, Neural Network)
- Backtests strategies with realistic transaction costs
- Provides detailed performance analysis and visualizations

## Features

### Data Processing
- Automated data download from Binance via CCXT
- Data quality validation and gap detection
- Caching system for efficient re-runs

### Feature Engineering
- **Price Features**: Returns, lags, momentum, rolling statistics
- **Volume Features**: Volume trends, relative volume, price-volume correlation
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, OBV, EMAs
- **Time Features**: Cyclical encoding for hour and day patterns

### Models
1. **Ridge Regression**: Linear baseline with L2 regularization
2. **XGBoost**: Gradient boosting with early stopping
3. **Neural Network**: PyTorch feed-forward network with batch normalization

### Evaluation
- **Risk Metrics**: Sharpe ratio, Sortino ratio, Calmar ratio, Omega ratio
- **Performance**: Total return, annual return, maximum drawdown
- **Trade Stats**: Win rate, profit factor, expected value
- **Statistical Tests**: Sharpe significance, permutation testing

### Backtesting
- Realistic transaction costs (maker/taker fees + slippage)
- Position tracking (long/short/neutral)
- Cost-adjusted returns
- Walk-forward validation

## Project Structure

```
quant_trading/
├── data/
│   ├── raw/              # Raw OHLCV data from Binance
│   ├── processed/        # Engineered features
│   └── cache/            # Cached downloads
├── src/
│   ├── data/
│   │   ├── download.py   # Data acquisition
│   │   └── split.py      # Time-series splitting
│   ├── features/
│   │   └── engineering.py # Feature creation
│   ├── models/
│   │   ├── linear.py     # Ridge regression
│   │   ├── ensemble.py   # XGBoost
│   │   └── neural.py     # PyTorch NN
│   └── evaluation/
│       ├── metrics.py           # Performance metrics
│       ├── backtesting.py       # Trading simulation
│       ├── visualization.py     # Plotting
│       └── walk_forward.py      # Walk-forward validation
├── models/saved/         # Trained models and scalers
├── outputs/              # Results, plots, reports
├── notebooks/            # Jupyter notebooks (optional)
├── config.yaml           # Configuration parameters
├── requirements.txt      # Python dependencies
├── main.py              # Main pipeline script
└── README.md            # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd quant_trading
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the complete pipeline:
```bash
cd quant_trading
python main.py
```

### Configuration

Edit `config.yaml` to customize:

```yaml
data:
  symbol: "BTC/USDT"
  start_date: "2023-10-01"
  end_date: "2024-10-01"
  timeframe: "1h"

model:
  train_ratio: 0.6
  validation_ratio: 0.2
  test_ratio: 0.2

costs:
  maker_fee: 0.0001   # 0.01%
  taker_fee: 0.0003   # 0.03%
  slippage: 0.0002    # 0.02%
```

### Running Individual Components

**Download data only:**
```bash
python -c "from src.data.download import download_data; import yaml; config = yaml.safe_load(open('config.yaml')); download_data(config)"
```

**Feature engineering:**
```bash
python src/features/engineering.py
```

**Train specific model:**
```bash
# Edit and run individual model files
python src/models/ensemble.py
```

## Pipeline Workflow

1. **Data Download** (5-30 min first time, instant after caching)
   - Fetches BTC/USDT hourly data from Binance
   - Validates data quality
   - Caches locally as Parquet

2. **Feature Engineering** (2-5 min)
   - Creates 40+ features from OHLCV
   - Handles NaN values
   - Saves processed features

3. **Data Splitting**
   - Temporal split: 60% train / 20% val / 20% test
   - No lookahead bias

4. **Normalization**
   - StandardScaler fitted on training set only
   - Applied to val and test sets

5. **Model Training** (5-15 min)
   - Ridge: Fast baseline
   - XGBoost: Best performing (typically)
   - Neural Network: Deep learning approach

6. **Evaluation**
   - Backtesting with transaction costs
   - Statistical significance testing
   - Performance metrics calculation

7. **Visualization & Reporting**
   - Equity curves
   - Drawdown analysis
   - Returns distribution
   - Rolling Sharpe ratio
   - Comprehensive text report

## Results

After running the pipeline, check:

- `outputs/performance_report.txt` - Detailed metrics
- `outputs/equity_curves.png` - Visual performance comparison
- `outputs/drawdowns.png` - Risk visualization
- `outputs/returns_distribution.png` - Return analysis
- `models/saved/` - Trained models and scalers

### Interpreting Results

**Sharpe Ratio**:
- \> 2.0: Excellent
- 1.5-2.0: Good
- 1.0-1.5: Moderate
- < 1.0: Needs improvement

**Max Drawdown**:
- < 15%: Good risk control
- 15-25%: Moderate risk
- \> 25%: High risk

**Win Rate**:
- \> 55%: Good
- 50-55%: Acceptable
- < 50%: Review strategy

## Advanced Features

### Walk-Forward Validation

Test strategy robustness over time:

```python
from src.evaluation.walk_forward import walk_forward_validation, analyze_walk_forward_consistency

# Add to main.py after feature engineering
wf_results = walk_forward_validation(features, config)
wf_analysis = analyze_walk_forward_consistency(wf_results)
```

### Custom Features

Add your own features in `src/features/engineering.py`:

```python
def create_custom_features(df):
    # Your custom feature logic
    df['my_feature'] = ...
    return df
```

### Hyperparameter Tuning

Use Optuna for optimization:

```python
import optuna
from src.models.ensemble import train_xgboost

def objective(trial):
    # Define hyperparameter search space
    # Train and evaluate model
    # Return metric to optimize
    pass

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
```

## Performance Optimization

**Speed up data download:**
- Data is cached after first download
- Use smaller date ranges for testing

**Reduce training time:**
- Lower XGBoost `n_estimators`
- Reduce Neural Network epochs
- Use smaller validation sets

**Memory optimization:**
- Use Parquet format (already implemented)
- Process data in chunks for very large datasets

## Common Issues

**Import Errors:**
```bash
# Ensure you're in the quant_trading directory
cd quant_trading
python main.py
```

**Network/API Errors:**
- Check internet connection
- Binance API may have rate limits
- Wait a few minutes and retry

**Out of Memory:**
- Reduce date range in config.yaml
- Use a machine with more RAM
- Close other applications

**Poor Performance:**
- Try different date ranges
- Adjust feature engineering
- Tune hyperparameters
- Check for data quality issues

## Risk Warnings

⚠️ **IMPORTANT**: This is for educational and research purposes only.

- Past performance does not guarantee future results
- Cryptocurrency trading is highly risky
- Always test on paper trading first
- Never invest more than you can afford to lose
- This code is provided as-is with no warranties

## Next Steps

After successful backtesting:

1. **Walk-Forward Validation**: Test consistency over time
2. **Paper Trading**: Simulate live trading without real money
3. **Risk Management**: Implement position sizing and stop losses
4. **Live Trading**: Only after extensive validation (use at your own risk)

## Contributing

Improvements welcome! Areas for contribution:
- Additional features
- New models (LSTM, Transformer, etc.)
- Better risk management
- Live trading integration
- More exchanges

## License

MIT License - See LICENSE file

## Acknowledgments

- CCXT for exchange connectivity
- XGBoost and PyTorch teams
- Technical Analysis library (ta)
- Binance for data access

## Contact

For questions or issues, please open a GitHub issue.

---

**Disclaimer**: Trading cryptocurrencies carries substantial risk. This software is for educational purposes only. The authors are not responsible for any financial losses incurred through the use of this software.
