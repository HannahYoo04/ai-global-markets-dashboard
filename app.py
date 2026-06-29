import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
from textblob import TextBlob

st.set_page_config(
    page_title="AI-Driven Global Markets Dashboard",
    layout="wide"
)

st.title("AI-Driven Global Markets Dashboard")

st.markdown("""
This dashboard monitors selected equity and FX instruments using Python.  
It combines price trends, moving averages, daily returns, volatility, simple trading signals and financial news sentiment analysis.

**Purpose:** To explore how data analytics and AI techniques can support market monitoring and trading-related decision-making.
""")

# 선택 가능한 종목 목록
tickers = {
    "S&P 500 ETF": "SPY",
    "Nasdaq ETF": "QQQ",
    "Nvidia": "NVDA",
    "AUD/USD": "AUDUSD=X",
    "Commonwealth Bank": "CBA.AX"
}

# 사이드바에서 종목 선택
selected_name = st.sidebar.selectbox(
    "Select market instrument",
    list(tickers.keys())
)

ticker = tickers[selected_name]

st.subheader(f"{selected_name} Price Data")

data = yf.download(ticker, period="6mo")

# yfinance 컬럼 정리
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# 이동평균 계산
data["20-day MA"] = data["Close"].rolling(window=20).mean()
data["50-day MA"] = data["Close"].rolling(window=50).mean()

# Daily Return 계산
data["Daily Return"] = data["Close"].pct_change()

# Volatility 계산
data["Volatility"] = data["Daily Return"].rolling(window=20).std() * np.sqrt(252)

st.write("Latest market data for:", ticker)

# 가장 최근 값 가져오기
latest_price = data["Close"].iloc[-1]
latest_return = data["Daily Return"].iloc[-1]
latest_volatility = data["Volatility"].iloc[-1]

col1, col2, col3 = st.columns(3)

col1.metric("Latest Price", f"{latest_price:.2f}")
col2.metric("Latest Daily Return", f"{latest_return * 100:.2f}%")
col3.metric("Annualised Volatility", f"{latest_volatility * 100:.2f}%")

st.subheader("Simple Trading Signal")

last_close = data["Close"].iloc[-1]
last_ma20 = data["20-day MA"].iloc[-1]
last_ma50 = data["50-day MA"].iloc[-1]

if last_ma20 > last_ma50 and last_close > last_ma20:
    signal = "Positive / Watch for bullish momentum"
elif last_ma20 < last_ma50 and last_close < last_ma20:
    signal = "Negative / Watch for downside risk"
else:
    signal = "Neutral / Mixed trend"

st.info(signal)

st.dataframe(data)

st.subheader("Price Chart with Moving Averages")

chart_data = data.reset_index()

fig = px.line(
    chart_data,
    x="Date",
    y=["Close", "20-day MA", "50-day MA"],
    title=f"{selected_name} Closing Price with 20-day and 50-day Moving Averages"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Daily Return Chart")

fig2 = px.line(
    chart_data,
    x="Date",
    y="Daily Return",
    title=f"{selected_name} Daily Returns"
)

st.plotly_chart(fig2, use_container_width=True)

st.subheader("Sample Financial News Sentiment Analysis")

sample_news = [
    "US stocks rise as investors expect interest rate cuts",
    "Australian dollar weakens after soft inflation data",
    "Technology shares fall amid concerns over high valuations",
    "Markets remain cautious ahead of central bank decision",
    "Bank shares gain as earnings outlook improves"
]

news_df = pd.DataFrame(sample_news, columns=["Headline"])

def get_sentiment(text):
    score = TextBlob(text).sentiment.polarity

    if score > 0.05:
        label = "Positive"
    elif score < -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return score, label

news_df[["Sentiment Score", "Sentiment"]] = news_df["Headline"].apply(
    lambda x: pd.Series(get_sentiment(x))
)

st.dataframe(news_df)

avg_sentiment = news_df["Sentiment Score"].mean()

st.subheader("AI-Generated Market Commentary")

if avg_sentiment > 0.05:
    commentary = "Overall news sentiment appears positive, suggesting improved market confidence. However, investors should continue monitoring volatility and macroeconomic data."
elif avg_sentiment < -0.05:
    commentary = "Overall news sentiment appears negative, suggesting cautious market conditions. Downside risks may remain if economic data or central bank guidance disappoints."
else:
    commentary = "Overall news sentiment appears mixed, suggesting uncertainty in the market. Price action and upcoming economic events should be monitored closely."

st.write(commentary)
