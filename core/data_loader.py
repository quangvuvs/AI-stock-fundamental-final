from __future__ import annotations
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = 'data'
SYMBOL_FILE = os.path.join(DATA_DIR, 'symbols.csv')

FALLBACK = ['FPT','HPG','VCB','SSI','VND','MWG','TCB','MBB','ACB','VPB','CTG','BID','STB','HDB','VIC','VHM','GAS','DGC','GEX','REE']

@st.cache_data(ttl=86400, show_spinner=False)
def load_symbols() -> list[str]:
    try:
        df = pd.read_csv(SYMBOL_FILE)
        col = 'symbol' if 'symbol' in df.columns else df.columns[0]
        syms = df[col].dropna().astype(str).str.upper().str.strip().unique().tolist()
        return sorted([s for s in syms if len(s) == 3 and s.isalpha()]) or FALLBACK
    except Exception:
        return FALLBACK


def _mock_data(symbol: str, days: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
    dates = pd.bdate_range(datetime.today() - timedelta(days=days*1.45), periods=days)
    drift = rng.normal(0.0005, 0.0002)
    rets = rng.normal(drift, 0.018, len(dates))
    close = 30 * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, 0.006, len(close)))
    high = np.maximum(open_, close) * (1 + rng.random(len(close))*0.018)
    low = np.minimum(open_, close) * (1 - rng.random(len(close))*0.018)
    vol = rng.integers(200000, 5000000, len(close))
    return pd.DataFrame({'time': dates, 'open': open_, 'high': high, 'low': low, 'close': close, 'volume': vol})

@st.cache_data(ttl=3600, show_spinner=False)
def get_price_data(symbol: str, days: int = 900, allow_mock: bool = True) -> pd.DataFrame:
    start = datetime.today() - timedelta(days=days)
    end = datetime.today()
    try:
        from vnstock import Vnstock
        stock = Vnstock().stock(symbol=symbol, source='VCI')
        df = stock.quote.history(start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), interval='1D')
        if df is None or df.empty:
            raise ValueError('empty data')
        df = df.copy(); df.columns = [str(c).lower() for c in df.columns]
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'])
        elif 'date' in df.columns:
            df['time'] = pd.to_datetime(df['date'])
        else:
            df['time'] = pd.to_datetime(df.index)
        for c in ['open','high','low','close','volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        return df.sort_values('time').dropna(subset=['open','high','low','close','volume'])
    except Exception:
        return _mock_data(symbol, min(900, max(260, days))) if allow_mock else pd.DataFrame()
