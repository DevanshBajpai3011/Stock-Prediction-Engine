import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Configure logging to print progress and info messages
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

def load_data(filepath: str = "sp500_cleaned.csv") -> pd.DataFrame:
    """
    Loads stock data from a CSV file.
    
    Parameters:
        filepath (str): Path to the cleaned CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataset with Date as the index.
    """
    logging.info(f"Loading cleaned stock data from '{filepath}'...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"The input file '{filepath}' was not found.")
    
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    logging.info(f"Successfully loaded dataset with shape: {df.shape}")
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates technical indicators:
      - 20-day Simple Moving Average (SMA)
      - 50-day Simple Moving Average (SMA)
      - 14-day Relative Strength Index (RSI)
    And drops any rows containing NaN values created by the rolling windows.
    
    Parameters:
        df (pd.DataFrame): Input dataframe.
        
    Returns:
        pd.DataFrame: Dataframe with new feature columns and without NaN values.
    """
    logging.info("Engineering features (SMA_20, SMA_50, RSI_14)...")
    df_features = df.copy()
    
    # 1. Calculate 20-day SMA
    df_features["SMA_20"] = df_features["Close"].rolling(window=20).mean()
    
    # 2. Calculate 50-day SMA
    df_features["SMA_50"] = df_features["Close"].rolling(window=50).mean()
    
    # 3. Calculate 14-day Relative Strength Index (RSI)
    delta = df_features["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # Use standard simple rolling averages for RSI
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    
    # Avoid division by zero by replacing zero losses with a small epsilon
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    df_features["RSI_14"] = 100 - (100 / (1 + rs))
    
    initial_len = len(df_features)
    # Drop rows that contain any NaN values from rolling windows
    df_features.dropna(subset=["SMA_20", "SMA_50", "RSI_14"], inplace=True)
    logging.info(f"Dropped {initial_len - len(df_features)} rows due to rolling window NaN values.")
    
    return df_features

def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a target column representing the next day's 'Close' price.
    Drops the last row since shifting leaves the target for that row as NaN.
    
    Parameters:
        df (pd.DataFrame): Dataframe with features.
        
    Returns:
        pd.DataFrame: Dataframe with 'Target' column and no NaN values.
    """
    logging.info("Creating target variable (next day's Close price)...")
    df_target = df.copy()
    df_target["Target"] = df_target["Close"].shift(-1)
    
    initial_len = len(df_target)
    # Drop the last row because the target for it will be NaN
    df_target.dropna(subset=["Target"], inplace=True)
    logging.info(f"Dropped {initial_len - len(df_target)} row(s) containing NaN in the target.")
    
    return df_target

def split_data_chronologically(df: pd.DataFrame, train_ratio: float = 0.8):
    """
    Splits features and target chronologically into training and testing sets.
    
    Parameters:
        df (pd.DataFrame): Dataframe with features and Target.
        train_ratio (float): Ratio of data to use for training (default: 0.8).
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    logging.info(f"Splitting data chronologically ({int(train_ratio*100)}% training, {int((1-train_ratio)*100)}% testing)...")
    
    features = ["Open", "High", "Low", "Close", "Volume", "SMA_20", "SMA_50", "RSI_14"]
    target = "Target"
    
    # Calculate partition point
    split_idx = int(len(df) * train_ratio)
    
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df[features]
    y_train = train_df[target]
    
    X_test = test_df[features]
    y_test = test_df[target]
    
    logging.info(f"Training set size: X_train={X_train.shape}, y_train={y_train.shape}")
    logging.info(f"Testing set size: X_test={X_test.shape}, y_test={y_test.shape}")
    
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    """
    Trains a RandomForestRegressor model on the training set.
    
    Parameters:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.
        
    Returns:
        RandomForestRegressor: Trained model.
    """
    logging.info("Training RandomForestRegressor model with 100 estimators...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    logging.info("Model training complete.")
    return model

def evaluate_and_plot(model: RandomForestRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> float:
    """
    Evaluates the model by predicting the test set, printing the MAE,
    and plotting the actual vs predicted values. Saves the plot as 'rf_predictions.png'.
    
    Parameters:
        model (RandomForestRegressor): The trained model.
        X_test (pd.DataFrame): Test set features.
        y_test (pd.Series): Actual test target values.
        
    Returns:
        float: Mean Absolute Error (MAE) on test set.
    """
    logging.info("Evaluating model on test set...")
    predictions = model.predict(X_test)
    
    # Calculate MAE
    mae = mean_absolute_error(y_test, predictions)
    logging.info(f"Evaluation results - Mean Absolute Error (MAE): {mae:.4f}")
    
    # Visualisation
    logging.info("Creating actual vs predicted stock price plot...")
    plt.figure(figsize=(12, 6))
    
    # Set nice style
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # Plotting values
    plt.plot(y_test.index, y_test.values, label='Actual Next Day Close', color='#2b5c8f', linewidth=1.5)
    plt.plot(y_test.index, predictions, label='Predicted Next Day Close', color='#e05a47', alpha=0.85, linewidth=1.5)
    
    # Aesthetics
    plt.title("S&P 500 Index: Actual vs. Predicted Next-Day Close Price", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Date", fontsize=11, labelpad=10)
    plt.ylabel("Price (USD)", fontsize=11, labelpad=10)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
    plt.tight_layout()
    
    # Save plot
    filename = "rf_predictions.png"
    plt.savefig(filename, dpi=300)
    plt.close()
    
    abs_plot_path = os.path.abspath(filename)
    logging.info(f"Plot successfully saved to: {abs_plot_path}")
    
    return mae

def main():
    logging.info("--- Starting Stock Prediction Machine Learning Pipeline ---")
    
    try:
        # Step 1: Load the cleaned data
        df = load_data("sp500_cleaned.csv")
        
        # Step 2: Feature Engineering
        df_engineered = engineer_features(df)
        
        # Step 3: Target Variable Creation
        df_final = create_target(df_engineered)
        
        # Step 4: Data Splitting
        X_train, X_test, y_train, y_test = split_data_chronologically(df_final)
        
        # Step 5: Model Training
        model = train_random_forest(X_train, y_train)
        
        # Step 6: Evaluation and Plotting
        mae = evaluate_and_plot(model, X_test, y_test)
        
        # Print final confirmation summary
        print("\n" + "="*50)
        print(" MODEL TRAINING AND EVALUATION COMPLETED")
        print("="*50)
        print(f"Model: RandomForestRegressor (n_estimators=100)")
        print(f"Test MAE: {mae:.2f} USD")
        print("Prediction plot saved as: rf_predictions.png")
        print("="*50 + "\n")
        
    except Exception as e:
        logging.critical(f"Machine learning pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
