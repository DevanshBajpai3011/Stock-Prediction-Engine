import os
import pandas as pd
import streamlit as st

# 1. Page Configuration: Set title to 'S&P 500 Prediction Dashboard' and use wide layout
st.set_page_config(
    page_title="S&P 500 Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium UI Theme Custom styling injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@400;700&display=swap');
    
    /* Global Typography & Font Family */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main {
        font-family: 'DM Sans', -apple-system, sans-serif !important;
    }
    
    /* Code / Data Monospace styling */
    code, pre, [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Headers Styling */
    h1, h2, h3, h4 {
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }
    
    /* Custom Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0c0c0f !important;
        border-right: 1px solid #1e1e24 !important;
    }
    
    /* Sidebar Text styling */
    [data-testid="stSidebar"] * {
        color: #fafafa !important;
    }
    
    /* Metric Cards Styling */
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.2);
    }
    
    /* Description card styling */
    .description-card {
        background-color: rgba(255, 255, 255, 0.015);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1.5rem;
        margin-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# 2. Load historical data from sp500_cleaned.csv
@st.cache_data
def load_historical_data():
    csv_file = "sp500_cleaned.csv"
    if not os.path.exists(csv_file):
        st.error(f"Error: Required file '{csv_file}' was not found. Please run the data pipeline script first.")
        st.stop()
    df = pd.read_csv(csv_file)
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)
    return df

try:
    df = load_historical_data()
    
    # Get latest record for stats
    most_recent_idx = df.index[-1]
    most_recent_date = most_recent_idx.strftime("%B %d, %Y")
    latest_record = df.iloc[-1]
    last_close = latest_record["Close"]
    last_volume = int(latest_record["Volume"])
    
    # 3. Create sidebar displaying most recent Close price and Volume
    st.sidebar.image("https://images.unsplash.com/photo-1611974789855-9c2a0a7236a3?auto=format&fit=crop&w=400&q=80", use_container_width=True)
    st.sidebar.title("Market Overview")
    st.sidebar.markdown(f"**Latest Trading Day:**\n`{most_recent_date}`")
    st.sidebar.divider()
    st.sidebar.metric(label="Latest Close Price", value=f"${last_close:,.2f}")
    st.sidebar.metric(label="Latest Volume", value=f"{last_volume:,}")
    st.sidebar.divider()
    st.sidebar.info("Dashboard visualizes predictive model outputs trained on S&P 500 historical prices (^GSPC).")

    # Header section on Main page
    st.title("📈 S&P 500 Prediction Dashboard")
    st.markdown("An interactive platform comparing classical machine learning and deep recurrent neural networks for index forecasting.")
    
    # 4. On the main page, display interactive line chart using st.line_chart()
    st.subheader("S&P 500 Historical Close Prices (Last 5 Years)")
    st.line_chart(df["Close"])
    
    # 5. Below the interactive chart, create two side-by-side columns
    col1, col2 = st.columns(2)
    
    # 6. Left Column: rf_predictions.png
    with col1:
        st.markdown("### Random Forest (Traditional ML)")
        rf_image_path = "rf_predictions.png"
        if os.path.exists(rf_image_path):
            st.image(rf_image_path, caption="Random Forest Regression - Actual vs Predicted (Test Period)", use_container_width=True)
        else:
            st.warning(f"Random Forest predictions plot ('{rf_image_path}') not found. Please execute random_forest_model.py.")
            
    # 7. Right Column: lstm_predictions.png
    with col2:
        st.markdown("### LSTM (Deep Learning)")
        lstm_image_path = "lstm_predictions.png"
        if os.path.exists(lstm_image_path):
            st.image(lstm_image_path, caption="LSTM Recurrent Neural Network - Actual vs Predicted (Test Period)", use_container_width=True)
        else:
            st.warning(f"LSTM predictions plot ('{lstm_image_path}') not found. Please execute lstm_model.py.")
            
    # 8. Add a brief text description explaining model methodologies
    st.markdown(
        """
        <div class="description-card">
            <h4>💡 Predictive Modeling Methodologies</h4>
            <p>We train and compare two distinct modeling methodologies on chronological splits (80% training, 20% testing):</p>
            <ul>
                <li><strong>Random Forest Regressor (Traditional ML)</strong>: Utilizes manual feature engineering. It constructs 20-day Simple Moving Average (SMA), 50-day SMA, and 14-day Relative Strength Index (RSI) features. Decision splits segment the feature space to make a regression prediction for next-day close price levels.</li>
                <li><strong>LSTM Network (Deep Learning)</strong>: Leverages sequential 3D memory. Rather than relying on manually engineered rolling average indicators, the LSTM analyzes a sliding window of the past 60 days of normalized closing prices to predict the 61st day's price, capturing non-linear temporal dependencies.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

except Exception as e:
    st.error(f"Failed to render dashboard: {e}")
