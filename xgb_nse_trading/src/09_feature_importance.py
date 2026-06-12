"""
Step 9: Feature Importance
===========================
Analyze feature importance using SHAP values and XGBoost gain
"""

import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureImportance:
    """Analyze and visualize feature importance"""
    
    def __init__(self, model, X_test, y_test):
        """
        Initialize with trained model and test data
        
        Args:
            model: Trained XGBRegressor
            X_test: Test features
            y_test: Test labels
        """
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.importance_gain = None
        self.importance_shap = None
    
    def xgboost_gain(self):
        """
        Get XGBoost feature importance (gain)
        
        Returns:
            pd.Series: Feature importance scores
        """
        importance = pd.Series(
            self.model.feature_importances_,
            index=self.X_test.columns
        ).sort_values(ascending=False)
        
        self.importance_gain = importance
        
        logger.info(f"✓ XGBoost Gain Importance:")
        logger.info(f"  Top 5:")
        for i, (feat, score) in enumerate(importance.head(5).items(), 1):
            logger.info(f"    {i}. {feat}: {score:.4f}")
        
        return importance
    
    def shap_values(self):
        """
        Calculate SHAP values for interpretability
        
        Returns:
            tuple: (shap_values, expected_value)
        """
        try:
            import shap
        except ImportError:
            logger.error("SHAP not installed. Run: pip install shap")
            return None, None
        
        logger.info("Calculating SHAP values...")
        
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(self.X_test)
        
        # Mean absolute SHAP
        shap_importance = pd.Series(
            np.mean(np.abs(shap_values), axis=0),
            index=self.X_test.columns
        ).sort_values(ascending=False)
        
        self.importance_shap = shap_importance
        
        logger.info(f"✓ SHAP Importance:")
        logger.info(f"  Top 5:")
        for i, (feat, score) in enumerate(shap_importance.head(5).items(), 1):
            logger.info(f"    {i}. {feat}: {score:.6f}")
        
        return shap_values, explainer.expected_value
    
    def plot_importance_comparison(self, save_path='feature_importance.png'):
        """
        Plot XGBoost gain vs SHAP importance
        
        Args:
            save_path: Path to save plot
        """
        if self.importance_gain is None or self.importance_shap is None:
            logger.error("Run xgboost_gain() and shap_values() first")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # XGBoost Gain
        self.importance_gain.head(15).plot(kind='barh', ax=ax1, color='steelblue')
        ax1.set_xlabel('Gain Score')
        ax1.set_title('Top 15 Features - XGBoost Gain')
        ax1.invert_yaxis()
        
        # SHAP
        self.importance_shap.head(15).plot(kind='barh', ax=ax2, color='coral')
        ax2.set_xlabel('Mean |SHAP|')
        ax2.set_title('Top 15 Features - SHAP Importance')
        ax2.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Saved to {save_path}")
        plt.close()
    
    def summary(self):
        """
        Print summary of feature importance
        """
        if self.importance_gain is None or self.importance_shap is None:
            logger.error("Run xgboost_gain() and shap_values() first")
            return
        
        logger.info(f"\n{'='*60}")
        logger.info(f"FEATURE IMPORTANCE SUMMARY")
        logger.info(f"{'='*60}")
        
        logger.info(f"\nXGBoost Gain (Top 10):")
        for i, (feat, score) in enumerate(self.importance_gain.head(10).items(), 1):
            logger.info(f"  {i:2d}. {feat:25s} {score:.6f}")
        
        logger.info(f"\nSHAP Importance (Top 10):")
        for i, (feat, score) in enumerate(self.importance_shap.head(10).items(), 1):
            logger.info(f"  {i:2d}. {feat:25s} {score:.6f}")


if __name__ == '__main__':
    # Example usage (run after previous steps)
    pass