from __future__ import annotations
import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for n in [10,20,50,100,150,200]:
        df[f'ma{n}'] = df['close'].rolling(n).mean()
    df['volume_ma20'] = df['volume'].rolling(20).mean()
    df['value'] = df['close'] * df['volume']
    df['value_ma20'] = df['value'].rolling(20).mean()
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - 100/(1+rs)
    ema12 = df['close'].ewm(span=12, adjust=False).mean(); ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26; df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    tp = (df['high']+df['low']+df['close'])/3
    rmf = tp * df['volume']
    pos = pd.Series(np.where(tp > tp.shift(1), rmf, 0), index=df.index)
    neg = pd.Series(np.where(tp < tp.shift(1), rmf, 0), index=df.index)
    df['mfi'] = 100 - 100/(1 + pos.rolling(14).sum()/neg.rolling(14).sum().replace(0, np.nan))
    tr = pd.concat([(df['high']-df['low']), (df['high']-df['close'].shift()).abs(), (df['low']-df['close'].shift()).abs()], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    plus_dm = (df['high'].diff()).clip(lower=0); minus_dm = (-df['low'].diff()).clip(lower=0)
    plus_di = 100*(plus_dm.rolling(14).mean()/df['atr']); minus_di = 100*(minus_dm.rolling(14).mean()/df['atr'])
    df['plus_di'] = plus_di; df['minus_di'] = minus_di
    df['adx'] = (100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)).rolling(14).mean()
    df['obv'] = (np.sign(df['close'].diff()).fillna(0)*df['volume']).cumsum()
    df['vwap20'] = (tp*df['volume']).rolling(20).sum()/df['volume'].rolling(20).sum()
    df['bb_mid'] = df['close'].rolling(20).mean(); df['bb_std'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2*df['bb_std']; df['bb_lower'] = df['bb_mid'] - 2*df['bb_std']
    for n in [5,20,60]:
        df[f'ret_{n}d'] = df['close'].pct_change(n)*100
    df['high_20'] = df['high'].rolling(20).max(); df['low_52w'] = df['low'].rolling(252).min(); df['high_52w'] = df['high'].rolling(252).max()
    return df
