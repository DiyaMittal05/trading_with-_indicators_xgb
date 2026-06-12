"""
Step 3: Data Merger
===================
Merge minute-level OHLCV data with daily FII flows
"""

import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataMerger:
    """Merge OHLCV and FII data"""
    
    @staticmethod
    def merge(df_ohlcv, df_fii):
        """
        Merge minute OHLCV with daily FII data
        
        Args:
            df_ohlcv: OHLCV DataFrame with DatetimeIndex
            df_fii: FII DataFrame with 'date' column
            
        Returns:
            pd.DataFrame: Merged data with FII columns broadcast to each minute
        """
        if df_ohlcv is None or df_fii is None:
            logger.error("Input data cannot be None")
            return None
        
        try:
            # Create copy to avoid modifying original
            df = df_ohlcv.copy()
            
            # Extract date from minute index
            df['date'] = df.index.date
            
            # Merge with FII data
            df = df.merge(
                df_fii[['date', 'net_fii', 'inflow', 'outflow']],
                on='date',
                how='left'
            )
            
            # Forward fill missing FII values (weekends/holidays)
            df['net_fii'] = df['net_fii'].fillna(method='ffill')
            df['inflow'] = df['inflow'].fillna(method='ffill')
            df['outflow'] = df['outflow'].fillna(method='ffill')
            
            # Drop date column (keep index)
            df = df.drop('date', axis=1)
            
            logger.info(f"✓ Merged data shape: {df.shape}")
            logger.info(f"  Columns: {list(df.columns)}")
            
            return df
        
        except Exception as e:
            logger.error(f"Merge error: {e}")
            return None
    
    @staticmethod
    def validate_merge(df):
        """
        Validate merged data quality
        
        Args:
            df: Merged DataFrame
            
        Returns:
            bool: True if valid
        """
        # Check for NaN in critical columns
        critical_cols = ['open', 'close', 'volume', 'net_fii']
        nan_count = df[critical_cols].isna().sum().sum()
        
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN values in critical columns")
            return False
        
        logger.info(f"✓ Validation passed")
        return True


if __name__ == '__main__':
    from data_loader import DataLoader
    from fii_loader import FIILoader
    
    loader = DataLoader()
    df_ohlcv = loader.load(symbol='RELIANCE', days=30)
    
    fii_loader = FIILoader()
    df_fii = fii_loader.load(days=30)
    
    if df_ohlcv is not None and df_fii is not None:
        merger = DataMerger()
        df_merged = merger.merge(df_ohlcv, df_fii)
        
        print(df_merged.head())
        print(f"\nShape: {df_merged.shape}")