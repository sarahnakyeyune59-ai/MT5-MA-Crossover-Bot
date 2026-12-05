# MT5-MA-Crossover-Bot

This is the code for a very simple Expert Advisor(bot) for
the algorithmic trading plataform MetaTrader 5.

This bot works using the moving average crossover strategy.
In this strategy, the bot calculates two moving averages 
over the given price, per default the price used is the closing 
price for the period.

When the short-term moving average crosses above the long-term 
average, the bot closes its current position and issues a buy order
with the given stop loss and take profit margins.

Similary, when the short-term moving average crosses under the long-term 
average, the bot closes its current position and issues a sell order.

The user can change several parameters like the periods of the averages,
the price used, the type of average, the stop loss and take profit margins
and the volume to be negociated.import pandas as pd
import numpy as np

class AdvancedUniversalAnalyzer:
    def __init__(self, data_source=None):
        """Initializes the analyzer with a file path or pandas DataFrame."""
        self.data = None
        if data_source is not None:
            self.load_data(data_source)

    def load_data(self, source):
        """Loads data from a CSV file path or directly from a pandas DataFrame."""
        if isinstance(source, str):
            try:
                self.data = pd.read_csv(source)
                print(f"[Success] Loaded CSV file: {source} (Shape: {self.data.shape})")
            except Exception as e:
                raise IOError(f"Failed to load CSV file: {e}")
        elif isinstance(source, pd.DataFrame):
            self.data = source.copy()
            print(f"[Success] Loaded DataFrame (Shape: {self.data.shape})")
        else:
            raise TypeError("Source must be a file path string (.csv) or a pandas DataFrame.")

    def get_summary(self):
        """Returns basic statistical descriptions for all numeric columns."""
        if self.data is None:
            return "No data loaded."
        return self.data.describe()

    def add_technical_indicators(self, price_column='Close', window_short=5, window_long=20):
        """
        Adds financial technical indicators (SMA, EMA, RSI, and Daily Returns) 
        if a price column is present in the dataset.
        """
        if self.data is None:
            print("No data loaded to calculate indicators.")
            return

        if price_column not in self.data.columns:
            print(f"Column '{price_column}' not found. Skipping technical indicators.")
            return

        df = self.data
        
        # 1. Simple Moving Averages (SMA)
        df[f'SMA_{window_short}'] = df[price_column].rolling(window=window_short).mean()
        df[f'SMA_{window_long}'] = df[price_column].rolling(window=window_long).mean()

        # 2. Exponential Moving Average (EMA)
        df[f'EMA_{window_long}'] = df[price_column].ewm(span=window_long, adjust=False).mean()

        # 3. Daily Percentage Returns
        df['Daily_Return'] = df[price_column].pct_change() * 100

        # 4. Relative Strength Index (RSI - 14 period default)
        delta = df[price_column].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        
        # Avoid division by zero
        rs = gain / loss.replace(0, np.nan)
        df['RSI_14'] = 100 - (100 / (1 + rs))

        print(f"[Success] Technical indicators added based on column '{price_column}'.")

    def detect_outliers(self, column, threshold=2.5):
        """Identifies anomalies or outlier rows in a specific numeric column using Z-score."""
        if self.data is None or column not in self.data.columns:
            return None
        
        col_data = self.data[column]
        mean = col_data.mean()
        std = col_data.std()
        
        if std == 0:
            return pd.DataFrame() # No variance

        z_scores = (col_data - mean) / std
        outliers = self.data[abs(z_scores) > threshold]
        return outliers

    def export_results(self, output_path='analyzed_output.csv'):
        """Exports the processed dataset to a new CSV file."""
        if self.data is not None:
            self.data.to_csv(output_path, index=False)
            print(f"[Success] Results successfully exported to {output_path}")
        else:
            print("No data available to export.")


# --- Execution Example ---
if __name__ == "__main__":
    print("--- Running Advanced Universal Analyzer Demo ---\n")

    # 1. Generate realistic mock time-series market data (e.g., Forex or Asset prices)
    np.random.seed(42)
    dates = pd.date_range(start='2026-01-01', periods=60, freq='D')
    base_price = 1.0850
    # Simulate random walk prices
    price_walk = base_price + np.cumsum(np.random.normal(0.0002, 0.002, size=60))
    volume_walk = np.random.randint(10000, 50000, size=60)

    mock_market_data = pd.DataFrame({
        'Date': dates,
        'Close': price_walk,
        'Volume': volume_walk
    })

    # 2. Initialize Analyzer
    analyzer = AdvancedUniversalAnalyzer(mock_market_data)

    # 3. View Statistical Summary
    print("\n--- Statistical Summary ---")
    print(analyzer.get_summary())

    # 4. Add Technical Indicators (SMA, EMA, RSI)
    analyzer.add_technical_indicators(price_column='Close')

    # 5. Detect Volatility Outliers in Volume
    volume_outliers = analyzer.detect_outliers(column='Volume', threshold=2.0)
    print(f"\n--- Volume Outliers Detected: {len(volume_outliers)} rows ---")
    if not volume_outliers.empty:
        print(volume_outliers[['Date', 'Close', 'Volume']].head())

    # 6. Preview Final Processed Data
    print("\n--- Sample of Processed Data (Last 5 Rows) ---")
    print(analyzer.data[['Date', 'Close', 'SMA_20', 'RSI_14']].tail())

    # 7. Export to CSV
    analyzer.export_results('market_analysis_results.csv')
