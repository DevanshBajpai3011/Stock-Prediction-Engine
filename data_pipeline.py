import os
import sys
import logging
import pandas as pd
import yfinance as yf

# Configure logging to print progress and confirmation messages
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

def download_sp500_data(ticker: str = "^GSPC", period: str = "5y") -> pd.DataFrame:
    """
    Downloads historical stock data using yfinance.
    
    Parameters:
        ticker (str): The ticker symbol to download (default: '^GSPC').
        period (str): The historical time period to retrieve (default: '5y').
        
    Returns:
        pd.DataFrame: Raw historical stock data.
    """
    logging.info(f"Downloading historical stock data for '{ticker}' for the last {period}...")
    try:
        ticker_obj = yf.Ticker(ticker)
        df = ticker_obj.history(period=period)
        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}' and period '{period}'.")
        logging.info(f"Successfully downloaded {len(df)} rows of raw data.")
        return df
    except Exception as e:
        logging.error(f"Error downloading data: {e}")
        raise

def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans stock dataframe:
      1. Extracts only Open, High, Low, Close, and Volume columns.
      2. Drops any rows with missing/NaN values.
      3. Ensures the dataframe index is formatted as a timezone-naive pandas datetime object.
      
    Parameters:
        df (pd.DataFrame): The raw dataframe from yfinance.
        
    Returns:
        pd.DataFrame: Cleaned dataframe.
    """
    logging.info("Cleaning the downloaded data...")
    
    # 1. Extract only the required columns
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    
    # Check if all required columns are present in the dataframe
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"The downloaded data is missing required columns: {missing_cols}")
        
    df_cleaned = df[required_cols].copy()
    
    # 2. Drop any rows with missing/NaN values
    initial_len = len(df_cleaned)
    df_cleaned = df_cleaned.dropna()
    dropped_count = initial_len - len(df_cleaned)
    if dropped_count > 0:
        logging.info(f"Dropped {dropped_count} rows containing missing/NaN values.")
    else:
        logging.info("No missing/NaN values found.")
        
    # 3. Ensure the index is formatted as a pandas datetime object
    df_cleaned.index = pd.to_datetime(df_cleaned.index)
    
    # Convert timezone-aware datetimes to timezone-naive (local wall clock time) for clean CSV serialization
    if df_cleaned.index.tz is not None:
        df_cleaned.index = df_cleaned.index.tz_localize(None)
        logging.info("Converted index datetimes to timezone-naive format.")
        
    return df_cleaned

def save_to_csv(df: pd.DataFrame, filename: str = "sp500_cleaned.csv") -> str:
    """
    Saves the cleaned dataframe to a local CSV file.
    
    Parameters:
        df (pd.DataFrame): The cleaned dataframe to save.
        filename (str): The filename for the output CSV.
        
    Returns:
        str: Absolute path of the saved file.
    """
    logging.info(f"Saving cleaned dataframe to local file '{filename}'...")
    try:
        # Save index (Date) as well
        df.to_csv(filename, index=True)
        abs_path = os.path.abspath(filename)
        logging.info(f"File successfully saved to: {abs_path}")
        return abs_path
    except Exception as e:
        logging.error(f"Error saving data to CSV: {e}")
        raise

def main():
    ticker = "^GSPC"
    period = "5y"
    output_filename = "sp500_cleaned.csv"
    
    logging.info("--- Starting S&P 500 Data Pipeline ---")
    
    try:
        # Step 1: Download data
        raw_df = download_sp500_data(ticker=ticker, period=period)
        
        # Step 2: Clean data
        cleaned_df = clean_stock_data(raw_df)
        
        # Step 3: Save data
        save_to_csv(cleaned_df, filename=output_filename)
        
        # Step 4: Print confirmation and statistics
        print("\n" + "="*50)
        print(" PIPELINE EXECUTION SUCCESSFUL")
        print("="*50)
        print(f"Total Shape of Cleaned Dataset: {cleaned_df.shape}")
        print("\nFirst Few Rows:")
        print(cleaned_df.head())
        print("="*50 + "\n")
        
    except Exception as e:
        logging.critical(f"Data pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
