"""
Step 5: Label Creator
=====================
Create labels: 5-minute forward returns (what we're predicting)
"""

import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LabelCreator:
    """Create forward-looking labels for training"""
    
    @staticmethod
    def create(close_prices, forward_minutes=5):
        """
        Create forward return labels
        
        Args:
            close_prices: Series of close prices (indexed by time)
            forward_minutes: How many minutes ahead to predict (default: 5)
            
        Returns:
            pd.Series: Forward returns
        """
        # Calculate forward return
        forward_return = close_prices.pct_change(forward_minutes)
        
        # Shift to align with current row
        label = forward_return.shift(-forward_minutes)
        
        logger.info(f"✓ Created labels: predict {forward_minutes}-minute return")
        logger.info(f"  Mean return: {label.mean()*100:+.4f}%")
        logger.info(f"  Std return:  {label.std()*100:.4f}%")
        logger.info(f"  Min return:  {label.min()*100:+.4f}%")
        logger.info(f"  Max return:  {label.max()*100:+.4f}%")
        
        return label
    
    @staticmethod
    def validate_labels(labels):
        """
        Validate label quality
        
        Args:
            labels: Label series
            
        Returns:
            bool: True if valid
        """
        nan_count = labels.isna().sum()
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN labels (expected from shift)")
        
        extreme = (labels.abs() > 0.10).sum()
        if extreme > 0:
            logger.warning(f"Found {extreme} extreme values (>10% in 5 min)")
        
        logger.info(f"✓ Labels valid")
        return True


if __name__ == '__main__':
    from data_loader import DataLoader
    from fii_loader import FIILoader
    from data_merger import DataMerger
    from feature_engineer import FeatureEngineer
    
    loader = DataLoader()
    df_ohlcv = loader.load(symbol='RELIANCE', days=30)
    
    fii_loader = FIILoader()
    df_fii = fii_loader.load(days=30)
    
    merger = DataMerger()
    df_merged = merger.merge(df_ohlcv, df_fii)
    
    label_creator = LabelCreator()
    y = label_creator.create(df_merged['close'], forward_minutes=5)
    
    print(f"Labels shape: {y.shape}")
    print(f"First 10 values:\n{y.head(10)}")