"""
Step 10: Backtest Engine
=========================
Walk-forward backtesting with detailed metrics
"""

import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WalkForwardBacktest:
    """Walk-forward backtesting"""
    
    def __init__(self, train_size=0.7, test_size=0.2, gap_days=1):
        """
        Initialize walk-forward backtest
        
        Args:
            train_size: Proportion for training
            test_size: Proportion for testing
            gap_days: Days gap between train and test
        """
        self.train_size = train_size
        self.test_size = test_size
        self.gap_days = gap_days
        self.results = []
    
    def run(self, X, y, n_windows=5):
        """
        Run walk-forward backtest
        
        Args:
            X: Feature DataFrame
            y: Label Series
            n_windows: Number of windows
            
        Returns:
            pd.DataFrame: Results per window
        """
        logger.info(f"Starting walk-forward backtest ({n_windows} windows)...")
        
        n_samples = len(X)
        window_size = n_samples // n_windows
        gap_size = self.gap_days * 375  # minutes per day
        
        for window in range(n_windows):
            logger.info(f"\nWindow {window + 1}/{n_windows}")
            
            # Define splits
            test_start = window * window_size
            test_end = test_start + window_size
            
            # No look-ahead: only train on data strictly before test
            train_end = test_start - gap_size
            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)
            
            if len(train_idx) < 100 or len(test_idx) < 50:
                logger.warning(f"  Insufficient data, skipping")
                continue
            
            # Get train/test
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]
            
            # Scale
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            model = XGBRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
                verbose=False,
                n_jobs=-1
            )
            
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_scaled)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            # Trading metrics
            strategy_returns = y_test.values * np.sign(y_pred)
            sharpe = (strategy_returns.mean() / strategy_returns.std()) * np.sqrt(252 * 375) if strategy_returns.std() > 0 else 0
            win_rate = (strategy_returns > 0).mean()
            
            # Max drawdown
            cumulative = np.cumprod(1 + strategy_returns)
            running_max = np.maximum.accumulate(cumulative)
            max_dd = ((cumulative - running_max) / running_max).min()
            
            result = {
                'window': window,
                'train_size': len(X_train),
                'test_size': len(X_test),
                'rmse': rmse,
                'sharpe': sharpe,
                'win_rate': win_rate,
                'max_dd': max_dd,
                'avg_return': strategy_returns.mean(),
                'total_return': strategy_returns.sum()
            }
            
            self.results.append(result)
            
            logger.info(f"  RMSE: {rmse:.6f} | Sharpe: {sharpe:.2f} | Win Rate: {win_rate:.1%} | Max DD: {max_dd:.1%}")
        
        results_df = pd.DataFrame(self.results)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"WALK-FORWARD SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Average Sharpe:     {results_df['sharpe'].mean():.2f}")
        logger.info(f"Average Win Rate:   {results_df['win_rate'].mean():.1%}")
        logger.info(f"Average Max DD:     {results_df['max_dd'].mean():.1%}")
        logger.info(f"Average Return/Min: {results_df['avg_return'].mean()*100:+.3f}%")
        
        return results_df


if __name__ == '__main__':
    # Example usage (run after previous steps)
    pass