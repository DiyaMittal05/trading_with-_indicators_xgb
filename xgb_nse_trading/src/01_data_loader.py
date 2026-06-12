"""
Step 1: Data Loader
====================
Fetch minute-level OHLCV data from Angel One SmartAPI for any NSE stock
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from pathlib import Path
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load minute-level OHLCV data from Angel One SmartAPI"""
    
    def __init__(self, api_key=None, client_code=None, password=None, totp=None):
        """
        Initialize Angel One connection
        
        Args:
            api_key: Angel One API key (or from env ANGEL_ONE_API_KEY)
            client_code: Client code (or from env ANGEL_ONE_CLIENT_CODE)
            password: Password (or from env ANGEL_ONE_PASSWORD)
            totp: TOTP token (or from env ANGEL_ONE_TOTP)
        """
        self.api_key = api_key or os.getenv('ANGEL_ONE_API_KEY')
        self.client_code = client_code or os.getenv('ANGEL_ONE_CLIENT_CODE')
        self.password = password or os.getenv('ANGEL_ONE_PASSWORD')
        self.totp = totp or os.getenv('ANGEL_ONE_TOTP')
        
        self.conn = None
        self.authenticated = False
        
        try:
            from smartapi import SmartConnect
            self.SmartConnect = SmartConnect
        except ImportError:
            logger.error("SmartAPI not installed. Run: pip install smartapi-python")
            raise
    
    def authenticate(self):
        """Authenticate with Angel One"""
        if not all([self.api_key, self.client_code, self.password, self.totp]):
            logger.error("Missing credentials. Set env vars or pass to __init__")
            return False
        
        try:
            self.conn = self.SmartConnect(api_key=self.api_key)
            session_data = self.conn.generateSession(
                clientcode=self.client_code,
                password=self.password,
                totp=self.totp
            )
            
            if not session_data.get('status'):
                logger.error(f"Auth failed: {session_data.get('message')}")
                return False
            
            logger.info(f"✓ Authenticated as {self.client_code}")
            self.authenticated = True
            return True
        
        except Exception as e:
            logger.error(f"Authentication error: {e}")
            return False
    
    def get_token_for_symbol(self, symbol):
        """
        Get instrument token for NSE symbol
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE')
            
        Returns:
            str: Token or None if not found
        """
        # Load from NSE symbol master CSV if available
        csv_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'ohlcv', 'nse_symbol_master_eq.csv')
        if os.path.exists(csv_path):
            import csv
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['SYMBOL'].upper() == symbol.upper():
                        # Token is not in the CSV, so we keep a small fallback map
                        # for the most common stocks that Angel One uses
                        break
        
        # Pre-configured token map for common stocks (fallback)
        token_map = {
            'RELIANCE': '2885', 'TCS': '11484', 'INFY': '2869',
            'WIPRO': '10049', 'LT': '3394', 'HDFC': '1333',
            'ITC': '1660', 'HUL': '2001', 'BAJAJ-AUTO': '2976',
            'MARUTI': '3456', 'ICICI BANK': '4963', 'HDFC BANK': '4673',
            'SBI': '4964', 'AXIS BANK': '5047', 'BHARTI AIRTEL': '5385',
            'TITAN': '6595', 'M&M': '6551', 'NESTL': '6721',
        }
        
        token = token_map.get(symbol.upper())
        if token:
            logger.info(f"✓ Token found for {symbol}: {token}")
            return token
        else:
            logger.error(f"Symbol {symbol} not in token map")
            return None
    def load(self, symbol, days=30, start_date=None, end_date=None):
        """
        Fetch minute-level OHLCV data
        
        Args:
            symbol: NSE stock symbol (e.g., 'RELIANCE')
            days: Number of days to fetch (default: 30)
            start_date: Start date as 'YYYY-MM-DD' (overrides days)
            end_date: End date as 'YYYY-MM-DD' (default: today)
            
        Returns:
            pd.DataFrame: OHLCV data with DatetimeIndex
        """
        if not self.authenticated:
            if not self.authenticate():
                return None
        
        # Get token
        token = self.get_token_for_symbol(symbol)
        if not token:
            return None
        
        # Calculate date range
        if end_date is None:
            end = datetime.now()
        else:
            end = datetime.strptime(end_date, '%Y-%m-%d')
        
        if start_date:
            start = datetime.strptime(start_date, '%Y-%m-%d')
        else:
            start = end - timedelta(days=days)
        
        logger.info(f"Fetching {symbol} ({start.date()} to {end.date()})")
        
        try:
            response = self.conn.getCandleData(
                mode='LTP',
                exchangeTokens=f"NSE|{token}",
                interval='1minute',
                fromdate=start.strftime('%d-%m-%Y'),
                todate=end.strftime('%d-%m-%Y')
            )
            
            if not response.get('status'):
                logger.error(f"API error: {response.get('message')}")
                return None
            
            data_key = f"NSE|{token}"
            if data_key not in response['data']:
                logger.error(f"No data for {symbol}")
                return None
            
            data = response['data'][data_key]
            logger.info(f"✓ Received {len(data)} bars")
            
            # Convert to DataFrame
            df = pd.DataFrame(data)
            df = df.rename(columns={
                'timestamp': 'time',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'volume': 'volume'
            })
            
            # Set datetime index
            df['time'] = pd.to_datetime(df['time'])
            df = df.set_index('time')
            df = df.sort_index()
            
            # Filter to NSE trading hours
            df = df.between_time('09:15', '15:30')
            
            logger.info(f"✓ Final shape: {df.shape}")
            logger.info(f"  Price: ₹{df['close'].min():.2f} - ₹{df['close'].max():.2f}")
            logger.info(f"  Volume: {df['volume'].mean():.0f} avg")
            
            return df
        
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            return None


if __name__ == '__main__':
    # Example usage
    loader = DataLoader()
    df = loader.load(symbol='RELIANCE', days=30)
    
    if df is not None:
        print(df.head())
        print(f"\nShape: {df.shape}")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")