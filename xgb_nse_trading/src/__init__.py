"""XGBoost NSE Minute Trading Pipeline

Modules:

- data_loader: Fetch OHLCV from Angel One SmartAPI
- fii_loader: Fetch daily FII flows
- data_merger: Merge minute + daily data
- feature_engineer: Build 31 technical + macro features
- label_creator: Create forward 5-minute return labels
- data_splitter: Time-safe train/test split + scaling
- model_trainer: XGBoost training with early stopping
- hyperparameter_tuner: Grid search & Bayesian optimization
- feature_importance: SHAP + gain analysis
- backtest_engine: Walk-forward backtesting
- results_reporter: Plots, CSVs, summary reports
"""
