# Stock Market Prediction Engine: ML vs. Deep Learning

## Aim
To reconstruct, modernize, and compare predictive financial models by utilizing both traditional machine learning and advanced deep learning architectures to forecast the S&P 500 index.

## Objective
1. Construct an automated data pipeline to extract and clean historical financial data.
2. Build a traditional Random Forest model utilizing engineered technical indicators.
3. Build a Long Short-Term Memory (LSTM) neural network utilizing 3D sequential sliding windows.
4. Compare the predictive accuracy of both models.
5. Develop an interactive web dashboard to visualize the historical data and model predictions side-by-side.

## Methodology & Techniques
*   Data Extraction & Cleaning: Automated pulling of Open, High, Low, Close, and Volume data. Missing values are dropped, and indices are converted to time-series datetime objects.
*   Feature Engineering (Traditional ML): Calculation of 20-day and 50-day Simple Moving Averages (SMA) alongside a 14-day Relative Strength Index (RSI) to provide momentum context.
*   Sequential Memory (Deep Learning): Application of `MinMaxScaler` to normalize data between 0 and 1, followed by reshaping 1D price data into 3D fixed sequences (60-day lookback windows) to train the neural network on temporal patterns.

## Technologies Used 
*   Language: Python 3.12
*   Data Pipeline: `yfinance`, `pandas`, `numpy`
*   Traditional ML Model: `scikit-learn` (Random Forest Regressor)
*   Deep Learning Model: `TensorFlow` / `Keras` (Sequential LSTM)
*   Front-End Dashboard: `Streamlit`
*   Environment Management: `uv`

---

## User Manual & Command List

1. Initial Setup
This project runs inside an isolated virtual environment (`tf-env`) to ensure dependency stability, specifically configured for Apple Silicon (M-series).
To recreate the environment, ensure `uv` is installed, then run:
Code:
uv venv --python 3.12 tf-env
uv pip install tensorflow tensorflow-metal scikit-learn matplotlib pandas yfinance streamlit --python tf-env

2. Running the Projects
Execute the following commands sequentially in the terminal to run the full pipeline:

Step 1: Generate the dataset
tf-env/bin/python data_pipeline.py

Step 2: Train the random forest model
tf-env/bin/python random_forest_model.py

Step 3: Train the LSTM model
tf-env/bin/python lstm_model.py

Step 4: Launch the Interactive Dashboard
tf-env/bin/python -m streamlit run app.py
