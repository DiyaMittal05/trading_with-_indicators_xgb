"""
Step 4: Feature Engineer
=========================
Engineer 31 features: 25 technical + 6 FII-based
"""

import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Build trading features from OHLCV and FII data"""
    
    def __init__(self, df):
        """
        Initialize with merged data
        
        Args:
            df: Merged OHLCV+FII DataFrame
        """
        self.df = df.copy()
        self.features = pd.DataFrame(index=df.index)
    
    def build(self):
        """
        Build all 31 features
        
        Returns:
            pd.DataFrame: Feature matrix (N, 31)
        """
        logger.info("Building features...")
        
        self._add_returns()
        self._add_moving_averages()
        self._add_rsi()
        self._add_atr()
        self._add_bollinger_bands()
        self._add_vwap()
        self._add_buy_pressure()
        self._add_time_features()
        self._add_volume_features()
        self._add_rolling_stats()
        self._add_macd()
        self._add_fii_features()
        
        # Drop NaN from warmup
        self.features = self.features.dropna()
        
        logger.info(f"✓ Built {len(self.features.columns)} features")
        logger.info(f"  Shape: {self.features.shape}")
        
        return self.features
    
    def _add_returns(self):
        """Add return features"""
        self.features['ret_1m'] = self.df['close'].pct_change(1)
        self.features['ret_5m'] = self.df['close'].pct_change(5)
        self.features['ret_15m'] = self.df['close'].pct_change(15)
    
    def _add_moving_averages(self):
        """Add moving average distance features"""
        for window in [5, 15, 30]:
            ma = self.df['close'].rolling(window).mean()
            self.features[f'dist_ma{window}'] = (self.df['close'] - ma) / ma
    
    def _add_rsi(self, window=14):
        """Add Relative Strength Index"""
        delta = self.df['close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        avg_gain = gain.rolling(window).mean()
        avg_loss = loss.rolling(window).mean()
        
        rs = avg_gain / avg_loss
        self.features['rsi'] = 100 - (100 / (1 + rs))
    
    def _add_atr(self, window=14):
        """Add Average True Range"""
        hl = self.df['high'] - self.df['low']
        hpc = (self.df['high'] - self.df['close'].shift(1)).abs()
        lpc = (self.df['low'] - self.df['close'].shift(1)).abs()
        
        true_range = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
        self.features['atr'] = true_range.rolling(window).mean()
    
    def _add_bollinger_bands(self, window=20):
        """Add Bollinger Band position"""
        mid = self.df['close'].rolling(window).mean()
        std = self.df['close'].rolling(window).std()
        self.features['bb_pos'] = (self.df['close'] - mid) / (2 * std)
    
    def _add_vwap(self):
        """Add VWAP and deviation (resets daily)"""
        df_temp = self.df.copy()
        df_temp['session'] = df_temp.index.date
        
        cumsum_pv = (df_temp['close'] * df_temp['volume']).groupby(df_temp['session']).cumsum()
        cumsum_v = df_temp['volume'].groupby(df_temp['session']).cumsum()
        
        vwap = cumsum_pv / cumsum_v
        self.features['vwap_dev'] = (df_temp['close'] - vwap) / vwap
    
    def _add_buy_pressure(self):
        """Add intrabar buy pressure"""
        self.features['buy_pressure'] = (
            (self.df['close'] - self.df['low']) /
            (self.df['high'] - self.df['low'] + 1e-9)
        )
    
    def _add_time_features(self):
        """Add time-of-day features"""
        self.features['minute_of_day'] = self.df.index.hour * 60 + self.df.index.minute
        self.features['time_since_open'] = self.features['minute_of_day'] - 555
        self.features['time_to_close'] = 900 - self.features['minute_of_day']
        self.features['is_opening_30min'] = (self.features['time_since_open'] <= 30).astype(int)
        self.features['is_closing_30min'] = (self.features['time_to_close'] <= 30).astype(int)
    
    def _add_volume_features(self):
        """Add volume-based features"""
        avg_vol = self.df['volume'].rolling(20).mean()
        self.features['vol_ratio'] = self.df['volume'] / (avg_vol + 1e-9)
        self.features['vol_trend'] = np.sign(self.df['volume'].diff())
    
    def _add_rolling_stats(self):
        """Add rolling statistics"""
        for window in [10, 20, 60]:
            self.features[f'rolling_mean_{window}'] = self.df['close'].rolling(window).mean()
            self.features[f'rolling_std_{window}'] = self.df['close'].rolling(window).std()
    
    def _add_macd(self, fast=12, slow=26, signal=9):
        """Add MACD indicator"""
        ema_fast = self.df['close'].ewm(span=fast).mean()
        ema_slow = self.df['close'].ewm(span=slow).mean()
        
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal).mean()
        
        self.features['macd'] = macd
        self.features['macd_signal'] = macd_signal
    
    def _add_fii_features(self):
        """Add FII-based features"""
        if 'net_fii' not in self.df.columns:
            logger.warning("FII data not available, skipping FII features")
            return
        
        self.features['fii_net_b'] = self.df['net_fii'] / 1e9
        self.features['fii_trend'] = np.sign(self.df['net_fii'].diff())
        self.features['fii_intensity_3d'] = self.df['net_fii'].rolling(3).mean() / 1e9
        self.features['is_heavy_fii_selling'] = (self.df['net_fii'] < -1e9).astype(int)


if __name__ == '__main__':
    from data_loader import DataLoader
    from fii_loader import FIILoader
    from data_merger import DataMerger
    
    loader = DataLoader()
    df_ohlcv = loader.load(symbol='RELIANCE', days=30)
    
    fii_loader = FIILoader()
    df_fii = fii_loader.load(days=30)
    
    merger = DataMerger()
    df_merged = merger.merge(df_ohlcv, df_fii)
    
    if df_merged is not None:
        engineer = FeatureEngineer(df_merged)
        X = engineer.build()
        
        print(X.head())
        print(f"\nShape: {X.shape}")