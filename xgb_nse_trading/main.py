"""
Main Pipeline Execution
=======================
Run the complete XGBoost trading model pipeline end-to-end.
"""

import logging
import sys
import os

# Ensure src/ is on path if running from elsewhere
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Execute complete pipeline"""
    
    logger.info("="*70)
    logger.info("XGBOOST NSE MINUTE TRADING MODEL - COMPLETE PIPELINE")
    logger.info("="*70)
    
    try:
        # Import all modules from src package
        from src.data_loader import DataLoader
        from src.fii_loader import FIILoader
        from src.data_merger import DataMerger
        from src.feature_engineer import FeatureEngineer
        from src.label_creator import LabelCreator
        from src.data_splitter import DataSplitter
        from src.model_trainer import ModelTrainer
        from src.hyperparameter_tuner import HyperparameterTuner
        from src.feature_importance import FeatureImportance
        from src.backtest_engine import WalkForwardBacktest
        from src.results_reporter import ResultsReporter
        
        # Step 1: Load OHLCV data
        logger.info("\n[STEP 1] Loading OHLCV Data")
        logger.info("-"*70)
        loader = DataLoader()
        df_ohlcv = loader.load(symbol='RELIANCE', days=30)
        if df_ohlcv is None:
            logger.error("Failed to load OHLCV data")
            return False
        
        # Step 2: Load FII data
        logger.info("\n[STEP 2] Loading FII Data")
        logger.info("-"*70)
        fii_loader = FIILoader()
        df_fii = fii_loader.load(days=30)
        if df_fii is None:
            logger.error("Failed to load FII data")
            return False
        
        # Step 3: Merge data
        logger.info("\n[STEP 3] Merging Data")
        logger.info("-"*70)
        merger = DataMerger()
        df_merged = merger.merge(df_ohlcv, df_fii)
        if df_merged is None:
            logger.error("Failed to merge data")
            return False
        
        # Step 4: Engineer features
        logger.info("\n[STEP 4] Engineering Features")
        logger.info("-"*70)
        engineer = FeatureEngineer(df_merged)
        X = engineer.build()
        if X is None or len(X) == 0:
            logger.error("Failed to engineer features")
            return False
        
        # Step 5: Create labels
        logger.info("\n[STEP 5] Creating Labels")
        logger.info("-"*70)
        label_creator = LabelCreator()
        y = label_creator.create(df_merged['close'])
        if y is None or len(y) == 0:
            logger.error("Failed to create labels")
            return False
        
        # Step 6: Split and scale data
        logger.info("\n[STEP 6] Splitting and Scaling Data")
        logger.info("-"*70)
        splitter = DataSplitter()
        X_train, X_test, y_train, y_test, scaler = splitter.split(X, y)
        if X_train is None:
            logger.error("Failed to split data")
            return False
        
        # Step 7: Train model
        logger.info("\n[STEP 7] Training Model")
        logger.info("-"*70)
        trainer = ModelTrainer()
        model = trainer.train(X_train, y_train, X_test, y_test)
        if model is None:
            logger.error("Failed to train model")
            return False
        
        # Step 8: Hyperparameter tuning (optional)
        logger.info("\n[STEP 8] Hyperparameter Tuning (Optional)")
        logger.info("-"*70)
        logger.info("Skipping hyperparameter tuning (can be enabled)")
        
        # Step 9: Feature importance
        logger.info("\n[STEP 9] Analyzing Feature Importance")
        logger.info("-"*70)
        importance_analyzer = FeatureImportance(model, X_test, y_test)
        importance_analyzer.xgboost_gain()
        importance_analyzer.summary()
        
        # Step 10: Walk-forward backtest
        logger.info("\n[STEP 10] Walk-Forward Backtest")
        logger.info("-"*70)
        backtest = WalkForwardBacktest()
        backtest_results = backtest.run(X, y, n_windows=5)
        if backtest_results is None or len(backtest_results) == 0:
            logger.error("Failed to run backtest")
            return False
        
        # Step 11: Generate report
        logger.info("\n[STEP 11] Generating Results Report")
        logger.info("-"*70)
        reporter = ResultsReporter(output_dir='data/results')
        reporter.generate_all(backtest_results, importance_analyzer.importance_gain)
        
        # Final summary
        logger.info("\n" + "="*70)
        logger.info("PIPELINE COMPLETE")
        logger.info("="*70)
        logger.info(f"\nKey Results:")
        logger.info(f"  Average Sharpe:    {backtest_results['sharpe'].mean():.2f}")
        logger.info(f"  Average Win Rate:  {backtest_results['win_rate'].mean():.1%}")
        logger.info(f"  Average Max DD:    {backtest_results['max_dd'].mean():.1%}")
        logger.info(f"\nResults saved to: data/results/")
        
        return True
    
    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error("Make sure all step files are in src/ and requirements are installed")
        return False
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
