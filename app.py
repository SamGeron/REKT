import os, math, time
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objs as go

import ccxt

# ---------- TA helpers ----------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    d = close.diff()
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    up_ema = pd.Series(up, index=close.index).ewm(alpha=1/period, adjust=False).mean()
    dn_ema = pd.Series(dn, index=close.index).ewm(alpha=1/period, adjust=False).mean()
    rs = up_ema / (dn_ema + 1e-12)
    return 100 - (100 / (1 + rs))

def macd(close: pd.Series, fast=12, slow=26, signal=9):
    macd_line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def last_cross(fast: pd.Series, slow: pd.Series):
    if len(fast) < 2:
        return None
    prev = fast.iloc[-2] - slow.iloc[-2]
    curr = fast.iloc[-1] - slow.iloc[-1]
    if prev <= 0 and curr > 0: return "bull"
    if prev >= 0 and curr < 0: return "bear"
    return None

# ---------- Data fetch ----------
def get_exchange(name: str):
    name = name.lower()
    if not hasattr(ccxt, name):
        raise RuntimeError(f"Unsupported exchange: {name}")
    ex = getattr(ccxt, name)({"enableRateLimit": True, "timeout": 20000})
    ex.load_markets()
    return ex

SYMBOL_ALIASES = {
    "kucoin": ["REKT/USDT"],
    "gateio": ["REKT/USDT"],
    "mexc": ["REKTCOIN/USDT","REKT/USDT"],
    "bybit": ["REKT/USDT"],
    "okx": ["REKT/USDT"],
}

def resolve_symbol(ex, symbol: str):
    if symbol in ex.markets: return symbol
    for alt in SYMBOL_ALIASES.get(ex.id, []):
        if alt in ex.markets: return alt
    # last resort
    hits = [s for s in ex.markets if "REKT" in s.upper()]
    if hits: return hits[0]
    raise RuntimeError(f"{symbol} not found on {ex.id}")

@st.cache_data(show_spinner=False, ttl=60)
def fetch_ohlcv_cached(exchange, symbol, timeframe, limit):
    o = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(o, columns=["ts","open","high","low","close","volume"])
    df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert("Australia/Sydney")
    return df

@st.cache_data(show_spinner=False, ttl=300)
def get_usdt_aud_rate():
    for ex_name, mkt in [("kraken","USDT/AUD"), ("bybit","USDT/AUD"), ("okx","USDT-AUD")]:
        try:
            ex = get_exchange(ex_name)
            if mkt not in ex.markets: continue
            t = ex.fetch_ticker(mkt)
            for k in ("last","close","bid","ask"):
                v = t.get(k)
                if isinstance(v,(int,float)) and v: return float(v)
        except Exception:
            pass
    return None

def verdict(df: pd.DataFrame):
    ema20, ema50, ema200 = df["ema20"].iloc[-1], df["ema50"].iloc[-1], df["ema200"].iloc[-1]
    price = df["close"].iloc[-1]
    rsi = df["rsi14"].iloc[-1]
    macd_v, macds_v = df["macd"].iloc[-1], df["macds"].iloc[-1]
    ma_trend = "bullish" if price > ema200 and ema20 > ema50 > ema200 else ("mixed" if price > ema200 else "bearish")
    rsi_state = "overbought" if rsi >= 70 else ("oversold" if rsi <= 30 else "neutral")
    macd_state = "bullish" if macd_v > macds_v else "bearish"
    if ma_trend=="bullish" and macd_state=="bullish" and rsi<75:
        bias = "Uptrend intact; buy-the-dip bias"
    elif macd_state=="bearish" or rsi_state=="overbought":
        bias = "Pullback risk high; wait for cooldown"
    else:
        bias = "Mixed; let price prove direction"
    return ma_trend, rsi_state, macd_state, bias

# ---------- UI ----------
st.set_page_config(page_title="REKT Analyzer", page_icon="📈", layout="wide")

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    ex_name = st.selectbox("Exchange", ["kucoin","gateio","mexc","bybit","okx"], index=0)
    symbol_in = st.text_input("Symbol", "REKT/USDT", help="On MEXC use REKTCOIN/USDT")
    timeframe = st.selectbox("Timeframe", ["15m","1h","4h","1d"], index=1)
    limit = st.slider("Candles", 300, 2000, 1200, step=100)
    manual_aud = st.text_input("AUD rate (optional)", "", placeholder="e.g. 1.49")
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    interval = st.slider("Refresh every (seconds)", 15, 300, 60, 15)
    show_rsi = st.checkbox("Show RSI panel", True)
    show_macd = st.checkbox("Show MACD panel", True)

    if auto_refresh:
        st.experimental_rerun  # hint to Streamlit that we might rerun
        st.autorefresh = st.experimental_rerun
        st.session_state._ticker = st.experimental_data_editor if False else None  # no-op to avoid lint

st.title("REKT Analyzer 📈")
st.caption("Interactive REKT/USDT analysis with EMA, RSI, MACD • auto-refresh")

# refresh Timer
if auto_refresh:
    st.experimental_set_query_params(_=str(int(time.time()//interval)))

# Fetch data
try:
    ex = get_exchange(ex_name)
    symbol = resolve_symbol(ex, symbol_in)
    # validate timeframe
    if getattr(ex,"timeframes",None) and timeframe not in ex.timeframes:
        st.error(f"{ex_name} does not support {timeframe}. Try one of: {', '.join(sorted(ex.timeframes.keys()))}")
        st.stop()
    df = fetch_ohlcv_cached(ex, symbol, timeframe, limit)
except Exception as e:
    st.error(f"Data fetch failed: {e}")
    st.stop()

# Indicators
df["ema20"] = ema(df["close"], 20)
df["ema50"] = ema(df["close"], 50)
df["ema200"] = ema(df["close"], 200)
df["rsi14"] = rsi_wilder(df["close"], 14)
macd_line, sig_line, hist = macd(df["close"], 12, 26, 9)
df["macd"], df["macds"], df["macdh"] = macd_line, sig_line, hist

# AUD rate
aud_rate = None
if manual_aud.strip():
    try:
        aud_rate = float(manual_aud)
    except:
        st.warning("AUD rate must be a number; falling back to auto")
if aud_rate is None:
    aud_rate = get_usdt_aud_rate()

# Top metrics
price = float(df["close"].iloc[-1])
price_aud = price * aud_rate if aud_rate else None
ema20, ema50, ema200 = [float(df[c].iloc[-1]) for c in ("ema20","ema50","ema200")]
rsi_val = float(df["rsi14"].iloc[-1])
macd_v, macds_v, macdh_v = [float(df[c].iloc[-1]) for c in ("macd","macds","macdh")]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Price (USDT)", f"{price:.10f}")
col2.metric("Price (AUD)" if price_aud else "Price (AUD)", f"{price_aud:.10f}" if price_aud else "—")
col3.metric("RSI(14)", f"{rsi_val:.2f}")
col4.metric("MACD − Signal", f"{(macd_v-macds_v):.8f}")

# Verdict
ma_trend, rsi_state, macd_state, bias = verdict(df)
st.success(
    f"**Trend:** {ma_trend.capitalize()}  •  **RSI:** {rsi_state} ({rsi_val:.2f})  •  "
    f"**MACD:** {macd_state}  •  **Bias:** {bias}"
)

# Chart: candlestick + EMAs
candles = go.Candlestick(
    x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Price"
)
ema20_l = go.Scatter(x=df["time"], y=df["ema20"], mode="lines", name="EMA20")
ema50_l = go.Scatter(x=df["time"], y=df["ema50"], mode="lines", name="EMA50")
ema200_l = go.Scatter(x=df["time"], y=df["ema200"], mode="lines", name="EMA200")

fig = go.Figure(data=[candles, ema20_l, ema50_l, ema200_l])
fig.update_layout(
    height=520, margin=dict(l=10,r=10,t=30,b=10), xaxis_rangeslider_visible=False,
    template="plotly_dark"
)
st.plotly_chart(fig, use_container_width=True)

# RSI / MACD panels
if show_rsi:
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=df["time"], y=df["rsi14"], mode="lines", name="RSI(14)"))
    fig_rsi.add_hline(y=70, line_dash="dot")
    fig_rsi.add_hline(y=30, line_dash="dot")
    fig_rsi.update_layout(height=200, margin=dict(l=10,r=10,t=20,b=10), template="plotly_dark")
    st.plotly_chart(fig_rsi, use_container_width=True)

if show_macd:
    fig_macd = go.Figure()
    fig_macd.add_trace(go.Scatter(x=df["time"], y=df["macd"], mode="lines", name="MACD"))
    fig_macd.add_trace(go.Scatter(x=df["time"], y=df["macds"], mode="lines", name="Signal"))
    fig_macd.add_trace(go.Bar(x=df["time"], y=df["macdh"], name="Hist"))
    fig_macd.update_layout(height=220, margin=dict(l=10,r=10,t=20,b=10), template="plotly_dark")
    st.plotly_chart(fig_macd, use_container_width=True)

st.caption("Data via CCXT. Times shown in Australia/Sydney.")
