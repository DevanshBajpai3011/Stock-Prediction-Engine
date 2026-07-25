import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

# Configure logging to print progress and info messages
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

# Set seeds for reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense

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

def create_sequences(data: np.ndarray, sequence_length: int = 60):
    """
    Creates 3D sliding window sequences for LSTM input.
    Each input X consists of sequence_length historical time steps,
    and target y is the next time step's price.
    
    Parameters:
        data (np.ndarray): Scaled 1D/2D close prices array.
        sequence_length (int): Number of lag steps (default: 60).
        
    Returns:
        tuple: (X, y) as numpy arrays.
    """
    logging.info(f"Creating sliding window sequences with length {sequence_length}...")
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i : i + sequence_length])
        y.append(data[i + sequence_length])
    return np.array(X), np.array(y)

def build_lstm_model(input_shape) -> Sequential:
    """
    Builds the Keras Sequential LSTM model with specified layers.
    
    Parameters:
        input_shape (tuple): Shape of the input sequences (sequence_length, num_features).
        
    Returns:
        Sequential: Compiled LSTM model.
    """
    logging.info("Building LSTM model architecture...")
    model = Sequential([
        # First LSTM layer with 50 units, return_sequences=True, and 20% Dropout
        LSTM(50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        # Second LSTM layer with 50 units, return_sequences=False, and 20% Dropout
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        # Dense output layer with 1 unit
        Dense(1)
    ])
    return model

def main():
    logging.info("--- Starting LSTM Deep Learning Stock Prediction Pipeline ---")
    
    try:
        # Step 1: Load data
        df = load_data("sp500_cleaned.csv")
        close_prices = df["Close"].values.reshape(-1, 1)
        
        # Step 2: Fit scaler ONLY on the training portion (first 80%) to prevent data leakage
        split_ratio = 0.8
        
        # We calculate the split point based on sequences later, but to scale cleanly without leakage
        # we can estimate train/test boundary on the raw data.
        # Length of sequences = total_len - 60
        # split_idx_seq = int((total_len - 60) * 0.8)
        # The index in raw data corresponding to the end of train targets is 60 + split_idx_seq
        total_len = len(close_prices)
        seq_len = 60
        split_idx_seq = int((total_len - seq_len) * split_ratio)
        train_boundary = seq_len + split_idx_seq
        
        logging.info(f"Fitting MinMaxScaler on training slice (first {train_boundary} rows)...")
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(close_prices[:train_boundary])
        
        # Transform the whole dataset
        scaled_close = scaler.transform(close_prices)
        
        # Step 3: Create sequences
        X, y = create_sequences(scaled_close, sequence_length=seq_len)
        
        # Step 4: Split sequences chronologically into 80% train and 20% test without shuffling
        X_train, X_test = X[:split_idx_seq], X[split_idx_seq:]
        y_train, y_test = y[:split_idx_seq], y[split_idx_seq:]
        
        logging.info(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        logging.info(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
        
        # Step 5: Build and compile LSTM model
        model = build_lstm_model(input_shape=(X_train.shape[1], 1))
        model.compile(optimizer="adam", loss="mean_squared_error")
        model.summary()
        
        # Step 6: Train the model
        logging.info("Training LSTM model for 25 epochs with batch size 32...")
        history = model.fit(
            X_train, y_train,
            epochs=25,
            batch_size=32,
            validation_split=0.1,  # Optional validation split for tracking training
            verbose=1
        )
        
        # Step 7: Predict on the test set
        logging.info("Generating predictions on the test set...")
        predictions = model.predict(X_test)
        
        # Step 8: Inverse transform predictions and actual values back to real dollar values
        predictions_dollars = scaler.inverse_transform(predictions.reshape(-1, 1))
        y_test_dollars = scaler.inverse_transform(y_test.reshape(-1, 1))
        
        # Calculate MAE
        mae = mean_absolute_error(y_test_dollars, predictions_dollars)
        logging.info(f"LSTM Test Mean Absolute Error (MAE): {mae:.4f} USD")
        
        # Step 9: Visualize results
        logging.info("Creating actual vs predicted LSTM stock price plot...")
        test_dates = df.index[seq_len + split_idx_seq :]
        
        plt.figure(figsize=(12, 6))
        
        # Set clean style
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        
        # Plotting values
        plt.plot(test_dates, y_test_dollars, label='Actual S&P 500 Close', color='#2b5c8f', linewidth=1.5)
        plt.plot(test_dates, predictions_dollars, label='LSTM Predicted Close', color='#e05a47', alpha=0.85, linewidth=1.5)
        
        # Aesthetics
        plt.title("S&P 500 Index: Actual vs. LSTM Predicted Close Price", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel("Date", fontsize=11, labelpad=10)
        plt.ylabel("Price (USD)", fontsize=11, labelpad=10)
        plt.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
        plt.tight_layout()
        
        # Save plot
        plot_filename = "lstm_predictions.png"
        plt.savefig(plot_filename, dpi=300)
        plt.close()
        
        abs_plot_path = os.path.abspath(plot_filename)
        logging.info(f"LSTM predictions plot successfully saved to: {abs_plot_path}")
        
        # Print final confirmation summary
        print("\n" + "="*50)
        print(" LSTM MODEL TRAINING AND EVALUATION COMPLETED")
        print("="*50)
        print(f"Model: LSTM (2 layers, 50 units, 20% Dropout)")
        print(f"Epochs: 25 | Batch Size: 32")
        print(f"Test MAE: {mae:.2f} USD")
        print("Prediction plot saved as: lstm_predictions.png")
        print("="*50 + "\n")
        
    except Exception as e:
        logging.critical(f"LSTM machine learning pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
