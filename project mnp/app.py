import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
import random

warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="INR Stock Portfolio Dashboard",
    page_icon="📈",
    layout="wide"
)

# --- Helper Functions ---

def fetch_stock_data(symbol, period="1y"):
    try:
        stock = yf.Ticker(symbol)
        data = stock.history(period=period)
        return data
    except Exception:
        return pd.DataFrame()

def fetch_live_price(symbol):
    today = datetime.now().strftime('%Y-%m-%d')
    try:
        intra = yf.Ticker(symbol).history(start=today, interval="1m")
        if not intra.empty:
            last = intra.iloc[-1]
            return last['Close'], intra.index[-1]
    except Exception:
        pass
    try:
        price = yf.Ticker(symbol).fast_info['lastPrice']
        return price, None
    except Exception:
        pass
    try:
        data = yf.Ticker(symbol).history(period="2d")
        price = data["Close"].iloc[-1]
        return price, data.index[-1]
    except Exception:
        return np.nan, None

def inr_convert_df(data):
    if data.empty or 'Close' not in data.columns:
        return data
    try:
        usd_inr = yf.download("INR=X", start=data.index.min(), end=data.index.max())["Close"]
    except Exception:
        return data
    # Make sure indexing is consistent and only 1D
    usd_inr.index = usd_inr.index.tz_localize(None)
    data.index = data.index.tz_localize(None)

    usd_inr = usd_inr.reindex(data.index, method='ffill').fillna(method='bfill')
    # Convert to 1D array matching data rows length
    usd_inr_values = usd_inr.values.flatten()
    
    for col in ['Open', 'High', 'Low', 'Close']:
        if col in data.columns:
            data[col] = data[col].values * usd_inr_values  # elementwise multiply matching 1D arrays

    return data


def calc_tech_feats(df):
    df = df.copy()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_10'] = df['Close'].ewm(span=10).mean()
    df['VOL_20'] = df['Close'].rolling(20).std()
    df['RET_5'] = df['Close'].pct_change(5)
    return df

def get_ml_prediction(df):
    df_feat = calc_tech_feats(df).dropna()
    if len(df_feat) < 30:
        return None, None, None
    X = df_feat[['SMA_20','SMA_50','EMA_10','VOL_20','RET_5']].fillna(0)
    y = df_feat['Close'].shift(-1).dropna()
    X = X[:-1]
    y = y
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    rf = RandomForestRegressor(n_estimators=100)
    lr = LinearRegression()
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    pred_rf = rf.predict([scaler.transform(X.tail(1))[0]])[0]
    pred_lr = lr.predict([scaler.transform(X.tail(1))[0]])[0]
    confidence = rf.score(X_test, y_test)
    return pred_rf, pred_lr, confidence

def get_buy_sell_signal(df):
    if len(df) < 2:
        return "HOLD"
    last = df.iloc[-1]
    prev = df.iloc[-2]
    if last['Close'] > last['SMA_20'] and last['EMA_10'] > prev['EMA_10']:
        return "BUY"
    elif last['Close'] < last['SMA_20'] and last['EMA_10'] < prev['EMA_10']:
        return "SELL"
    return "HOLD"

def get_demo_sentiment(symbol):
    score = random.uniform(-1, 1)
    return {
        "compound": score,
        "pos": abs(min(score, 0)),
        "neg": abs(max(score, 0)),
        "neu": 1 - abs(score),
        "news": [
            f"{symbol} in the spotlight for latest results",
            f"{symbol} sees {'bullish' if score>0 else 'bearish'} investor sentiment today"
        ]
    }

def create_advanced_chart(data, symbol):
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f'{symbol} Price Action & Moving Averages', 'Volume', 'MACD', 'RSI & Stochastic'),
        row_heights=[0.5, 0.15, 0.2, 0.15]
    )
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=data.index, open=data['Open'], high=data['High'], low=data['Low'], close=data['Close'],
        name='Price', increasing_line_color='#00ff88', decreasing_line_color='#ff4444'), row=1, col=1)

    # MAs
    colors = ['#ff9500', '#007aff', '#5856d6']
    mas = [('SMA_20', 'SMA 20'), ('SMA_50', 'SMA 50')]
    for i, (ma_col, ma_name) in enumerate(mas):
        if ma_col in data.columns and not data[ma_col].isna().all():
            fig.add_trace(go.Scatter(x=data.index, y=data[ma_col],
                                     line=dict(color=colors[i], width=1.5), name=ma_name), row=1, col=1)

    # Volume
    volume_colors = ['#00ff88' if data['Close'].iloc[i] >= data['Open'].iloc[i] else '#ff4444' for i in range(len(data))]
    fig.add_trace(go.Bar(x=data.index, y=data['Volume'], marker_color=volume_colors, name='Volume', opacity=0.7), row=2, col=1)

    # MACD indicator placeholders (simplified)
    macd = data['Close'].ewm(span=12).mean() - data['Close'].ewm(span=26).mean()
    macd_signal = macd.ewm(span=9).mean()
    macd_hist = macd - macd_signal
    fig.add_trace(go.Scatter(x=data.index, y=macd, line=dict(color='#007aff', width=2), name='MACD'), row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=macd_signal, line=dict(color='#ff9500', width=2), name='Signal'), row=3, col=1)
    histogram_colors = ['#00ff88' if val >= 0 else '#ff4444' for val in macd_hist]
    fig.add_trace(go.Bar(x=data.index, y=macd_hist, marker_color=histogram_colors, name='Histogram', opacity=0.6), row=3, col=1)

    # RSI and stochastic oscillator (simplified)
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    fig.add_trace(go.Scatter(x=data.index, y=rsi, line=dict(color='#af52de', width=2), name='RSI'), row=4, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.7, row=4, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.7, row=4, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.5, row=4, col=1)

    fig.update_layout(
        title=f'{symbol} - Technical Analysis',
        height=900,
        template='plotly_dark',
        showlegend=True
    )

    for i in range(1, 4):
        fig.update_xaxes(showticklabels=False, row=i, col=1)

    return fig

# --- Sidebar Controls ---
st.sidebar.header("Portfolio Settings")

show_sentiment = st.sidebar.checkbox("Show Sentiment Analysis", True)
show_portfolio = st.sidebar.checkbox("Show My Portfolio", True)
show_signal = st.sidebar.checkbox("Show Buy/Sell Alert", True)
show_prediction = st.sidebar.checkbox("ML Price Prediction", True)
show_ta = st.sidebar.checkbox("Technical Analysis", True)
if st.sidebar.button("Refresh Data"):
    st.cache_data.clear()
    st.experimental_rerun()

portfolio = pd.DataFrame()
if show_portfolio:
    st.sidebar.subheader("Portfolio Entry")
    num = st.sidebar.number_input("Number of stocks in your portfolio", min_value=1, max_value=20, value=3)
    symbols, qtys, avg_prices = [], [], []
    for i in range(num):
        col1, col2, col3 = st.sidebar.columns([2,1,1])
        with col1:
            default_symbol = ['RELIANCE.NS','TCS.NS','INFY.NS'][i] if i < 3 else ''
            symbol = st.text_input(f"Stock #{i+1}", default_symbol, key=f"symb_{i}").upper().strip()
        with col2:
            qty = st.number_input(f"Qty {i+1}", 1, 10**6, 5, 1, key=f"qty_{i}")
        with col3:
            avgp = st.number_input(f"Avg Price {i+1} (₹)", min_value=1., value=1700. + 500*i, step=1., key=f"avgp_{i}")
        symbols.append(symbol)
        qtys.append(qty)
        avg_prices.append(avgp)
    portfolio = pd.DataFrame({"Symbol":symbols, "Qty":qtys, "Avg_Price":avg_prices})

# --- Main Application ---

st.title("🚀 INR Stock Portfolio & AI Dashboard")
st.markdown("*Advanced technical analysis with machine learning predictions*")

selected_stock = None
if show_portfolio and not portfolio.empty:
    selected_stock = st.selectbox("Analyze Stock from Portfolio", portfolio['Symbol'].unique())
else:
    default_stocks = ['RELIANCE.NS','TCS.NS','INFY.NS']
    selected_stock = st.selectbox("Select Stock to Analyze", default_stocks)

is_india_stock = selected_stock.endswith('.NS') or selected_stock.endswith('.BO')
st.write(f"Analyzing **{selected_stock}** ({'INR' if is_india_stock else 'USD → INR'})")

# Fetch data
data = fetch_stock_data(selected_stock)
if not is_india_stock:
    data = inr_convert_df(data)
data = calc_tech_feats(data)

# Show live price
live_price, live_dt = fetch_live_price(selected_stock)
st.metric("Today's Price (₹)", f"{live_price:,.2f}" if not pd.isna(live_price) else "N/A")
if live_dt is not None:
    st.caption(f"Last update: {live_dt}")

# Buy/Sell/Hold Signal
if show_signal:
    signal = get_buy_sell_signal(data)
    if signal == "BUY":
        st.success("✅ AI Signal: BUY")
    elif signal == "SELL":
        st.error("🚨 AI Signal: SELL")
    else:
        st.warning("⏸️ HOLD - No clear signal")

# ML Prediction
if show_prediction:
    pred_rf, pred_lr, conf = get_ml_prediction(data)
    col1, col2, col3 = st.columns(3)
    with col1:
        if pred_rf is not None:
            st.metric("Random Forest Predicted Next Price (₹)", f"{pred_rf:,.2f}")
        else:
            st.write("Not enough data for RF Prediction")
    with col2:
        if pred_lr is not None:
            st.metric("Linear Regression Predicted Next Price (₹)", f"{pred_lr:,.2f}")
        else:
            st.write("Not enough data for LR Prediction")
    with col3:
        if conf is not None:
            st.info(f"RF Model Confidence: {conf*100:.1f}%")

# Sentiment Analysis (Demo)
if show_sentiment:
    st.subheader("📰 Sentiment Analysis (Demo)")
    sentiment = get_demo_sentiment(selected_stock)
    st.metric("Market Sentiment Score", f"{sentiment['compound']:+.2f}")
    st.write(f"Positive: {sentiment['pos']:.2f} | Negative: {sentiment['neg']:.2f} | Neutral: {sentiment['neu']:.2f}")
    st.markdown("**Recent News:**")
    for item in sentiment['news']:
        st.info(item)

# Portfolio display and calculations
if show_portfolio and not portfolio.empty:
    st.subheader("💼 My Portfolio (Live Valuation)")
    live_vals, dates = [], []
    for sym in portfolio["Symbol"]:
        price, dt = fetch_live_price(sym)
        live_vals.append(price)
        dates.append(dt)
    portfolio["Live Price"] = live_vals
    portfolio["Date"] = dates
    portfolio["Value (₹)"] = portfolio["Live Price"] * portfolio["Qty"]
    portfolio["P/L (₹)"] = (portfolio["Live Price"] - portfolio["Avg_Price"]) * portfolio["Qty"]
    total_val = portfolio["Value (₹)"].sum()
    total_pl = portfolio["P/L (₹)"].sum()
    profitable = portfolio[portfolio["P/L (₹)"] > 0].reset_index(drop=True)
    loss_pos = portfolio[portfolio["P/L (₹)"] <= 0].reset_index(drop=True)

    st.markdown("#### 📈 Profitable Stocks")
    if not profitable.empty:
        styled_prof = profitable.sort_values("P/L (₹)", ascending=False).style.background_gradient(subset=["P/L (₹)"], cmap="Greens").format({"Live Price": "₹{:.2f}", "Value (₹)": "₹{:.2f}", "P/L (₹)": "₹{:.2f}"})
        st.dataframe(styled_prof, use_container_width=True)
    else:
        st.info("No profitable stocks currently.")

    st.markdown("#### 📉 Loss Holdings")
    if not loss_pos.empty:
        styled_loss = loss_pos.sort_values("P/L (₹)").style.background_gradient(subset=["P/L (₹)"], cmap="Reds").format({"Live Price": "₹{:.2f}", "Value (₹)": "₹{:.2f}", "P/L (₹)": "₹{:.2f}"})
        st.dataframe(styled_loss, use_container_width=True)
    else:
        st.info("All positions are profitable!")

    colA, colB = st.columns(2)
    colA.metric("Total Portfolio Value (₹)", f"{total_val:,.2f}")
    colB.metric("Total P/L (₹)", f"{total_pl:+,.2f}")

# Technical Analysis Chart
if show_ta:
    st.subheader(f"📈 Technical Analysis - {selected_stock}")
    chart = create_advanced_chart(data, selected_stock)
    st.plotly_chart(chart, use_container_width=True)


# Additional Analysis Tabs
    # Additional Analysis Tabs
st.markdown("---")
tab1, tab2, tab3 = st.tabs(["📋 Company Info", "📊 Raw Data", "🔧 Technical Indicators"])

with tab1:
    if not data.empty:
        stock_info = yf.Ticker(selected_stock).info
        col1, col2 = st.columns(2)

        with col1:
            st.write("### 🏢 Company Details")
            company_info = {
                "Company Name": stock_info.get('longName', 'N/A'),
                "Sector": stock_info.get('sector', 'N/A'),
                "Industry": stock_info.get('industry', 'N/A'),
                "Country": stock_info.get('country', 'N/A'),
                "Website": stock_info.get('website', 'N/A'),
                "Employees": f"{stock_info.get('fullTimeEmployees', 'N/A'):,}" if stock_info.get('fullTimeEmployees') else 'N/A'
            }
            for key, value in company_info.items():
                st.write(f"**{key}:** {value}")

        with col2:
            st.write("### 📈 Financial Metrics")
            financial_info = {
                "P/E Ratio": f"{stock_info.get('trailingPE', 'N/A'):.2f}" if stock_info.get('trailingPE') else 'N/A',
                "Forward P/E": f"{stock_info.get('forwardPE', 'N/A'):.2f}" if stock_info.get('forwardPE') else 'N/A',
                "PEG Ratio": f"{stock_info.get('pegRatio', 'N/A'):.2f}" if stock_info.get('pegRatio') else 'N/A',
                "Price to Book": f"{stock_info.get('priceToBook', 'N/A'):.2f}" if stock_info.get('priceToBook') else 'N/A',
                "Dividend Yield": f"{stock_info.get('dividendYield', 0)*100:.2f}%" if stock_info.get('dividendYield') else 'N/A',
                "Beta": f"{stock_info.get('beta', 'N/A'):.2f}" if stock_info.get('beta') else 'N/A',
                "52W High": f"${stock_info.get('fiftyTwoWeekHigh', 'N/A'):.2f}" if stock_info.get('fiftyTwoWeekHigh') else 'N/A',
                "52W Low": f"${stock_info.get('fiftyTwoWeekLow', 'N/A'):.2f}" if stock_info.get('fiftyTwoWeekLow') else 'N/A'
            }
            for key, value in financial_info.items():
                st.write(f"**{key}:** {value}")
    else:
        st.warning("Company information not available")

with tab2:
    st.write("### 📊 Recent Price Data")
    if not data.empty:
        display_data = data[['Open', 'High', 'Low', 'Close', 'Volume']].tail(20).copy()
        display_data.index = display_data.index.strftime('%Y-%m-%d')
        st.dataframe(display_data, use_container_width=True)

        csv = display_data.to_csv()
        st.download_button(
            label="📥 Download Data as CSV",
            data=csv,
            file_name=f'{selected_stock}_stock_data.csv',
            mime='text/csv'
        )
    else:
        st.warning("No data available")

with tab3:
    st.write("### 🔧 Technical Indicators (Last 10 Days)")
    tech_columns = ['Close', 'SMA_20', 'SMA_50', 'EMA_10', 'VOL_20', 'RET_5']
    available_columns = [col for col in tech_columns if col in data.columns]
    if available_columns:
        tech_data = data[available_columns].tail(10)
        tech_data.index = tech_data.index.strftime('%Y-%m-%d')
        st.dataframe(tech_data.round(3), use_container_width=True)
    else:
        st.warning("Technical indicators not available")

      

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🚀 <strong>AI Stock Dashboard</strong> - Professional technical analysis with machine learning</p>
        <p><em>⚠️ This is for educational purposes only. Not financial advice.</em></p>
        <p>Built with ❤️ by YourName</p>
        <p>📊 Powered by <a href='https://plotly.com' target='_blank'>Plotly</a> and <a href='https://streamlit.io' target='_blank'>Streamlit</a></p>
    </div>
    """,
    unsafe_allow_html=True
)
