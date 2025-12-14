import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

# ================= CONFIG =================

st.set_page_config(
    page_title="Pro Market Analytics",
    page_icon="📈",
    layout="wide",
)

# ================= SIDEBAR =================

st.sidebar.title("📊 Pro Market Analytics")

ticker = st.sidebar.text_input("Stock Symbol", "RELIANCE.NS")
benchmark = st.sidebar.text_input("Benchmark", "^NSEI")
period = st.sidebar.selectbox("Period", ["6mo", "1y", "2y", "5y"], index=1)
interval = st.sidebar.selectbox("Interval", ["1d", "1wk"])

st.sidebar.markdown("---")
st.sidebar.caption("🚀 Built by Samarjeet Singh")

# ================= DATA =================

@st.cache_data
def fetch(symbol, period, interval):
    df = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        return df

    # ✅ FIX 1: Flatten MultiIndex columns (yfinance bug)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    return df

def indicators(df):
    df = df.copy()

    df["Return"] = df["Close"].pct_change()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()

    # RSI
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / (loss.rolling(14).mean() + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    return df.dropna()

def risk(df):
    r = df["Return"]
    return {
        "Return %": (1 + r).prod() - 1,
        "Volatility %": r.std() * np.sqrt(252),
        "Max Drawdown %": (df["Close"] / df["Close"].cummax() - 1).min(),
    }

# ================= LOAD =================

df = fetch(ticker, period, interval)
if df.empty:
    st.error("❌ Invalid ticker or no data available")
    st.stop()

df = indicators(df)

bench = fetch(benchmark, period, interval)
if not bench.empty:
    bench["Return"] = bench["Close"].pct_change()

# ================= TITLE =================

st.title("📈 Pro Market Analytics Dashboard")

# ================= METRICS (SAFE SCALARS) =================

last_close = float(df["Close"].iloc[-1])
ma20 = float(df["MA20"].iloc[-1])
ma50 = float(df["MA50"].iloc[-1])
rsi = float(df["RSI"].iloc[-1])
macd = float(df["MACD"].iloc[-1])

trend = "Bullish 🟢" if ma20 > ma50 else "Bearish 🔴"

c1, c2, c3, c4 = st.columns(4)

c1.metric("Last Price", f"{last_close:.2f}")
c2.metric("Trend", trend)
c3.metric("RSI", f"{rsi:.1f}")
c4.metric("MACD", f"{macd:.2f}")

# ================= CANDLESTICK =================

st.subheader("📊 Price Action")

fig = go.Figure()

fig.add_trace(
    go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price",
    )
)

fig.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], name="MA20"))
fig.add_trace(go.Scatter(x=df["Date"], y=df["MA50"], name="MA50"))

fig.update_layout(
    height=550,
    xaxis_rangeslider_visible=False,
)

st.plotly_chart(fig, use_container_width=True)

# ================= INDICATORS =================

st.subheader("📉 RSI & MACD")

c1, c2 = st.columns(2)

with c1:
    st.line_chart(df.set_index("Date")[["RSI"]])

with c2:
    st.line_chart(df.set_index("Date")[["MACD", "Signal"]])

# ================= RISK =================

st.subheader("⚖️ Risk & Benchmark")

stock_risk = risk(df)

c1, c2 = st.columns(2)

with c1:
    st.markdown(f"**{ticker}**")
    for k, v in stock_risk.items():
        st.metric(k, f"{v*100:.2f}%")

with c2:
    if not bench.empty:
        bench_risk = risk(bench)
        st.markdown(f"**{benchmark}**")
        for k, v in bench_risk.items():
            st.metric(k, f"{v*100:.2f}%")
    else:
        st.warning("Benchmark data unavailable")

# ================= PERFORMANCE =================

st.subheader("📈 Relative Performance")

if not bench.empty:
    merged = pd.concat(
        [
            df.set_index("Date")[["Close"]].rename(columns={"Close": ticker}),
            bench.set_index("Date")[["Close"]].rename(columns={"Close": benchmark}),
        ],
        axis=1,
    ).dropna()

    st.line_chart(merged / merged.iloc[0])
else:
    st.info("Benchmark comparison not available")
