from __future__ import annotations
import numpy as np
import pandas as pd
from core.fundamental import build_fundamental_row, _mock_fundamental, fundamental_score, fundamental_comment


def build_fast_fundamental_row(symbol: str, price: float | None = None) -> dict:
    data = _mock_fundamental(symbol, price)
    score, reasons = fundamental_score(data)
    row = data.copy()
    row['Fundamental Score'] = score
    row['AI nhận xét cơ bản'] = fundamental_comment(data, score, reasons)
    row['Lý do cơ bản'] = ' | '.join(reasons)
    return row


def technical_sync(df: pd.DataFrame) -> int:
    x = df.iloc[-1]; p = df.iloc[-2]; score = 0
    if x['close'] > x['ma20'] > x['ma50']: score += 25
    if x['rsi'] >= 50: score += 15
    if x['macd'] > x['macd_signal']: score += 20
    if x['plus_di'] > x['minus_di'] and x['adx'] > 18: score += 20
    if x['close'] > x['vwap20']: score += 10
    if x['close'] > p['close']: score += 10
    return min(int(score), 100)

def smart_money(df: pd.DataFrame) -> tuple[int,str]:
    x = df.iloc[-1]; p = df.iloc[-2]
    vr = x['volume']/x['volume_ma20'] if x['volume_ma20'] else 0
    valr = x['value']/x['value_ma20'] if x['value_ma20'] else 0
    score = 0
    if vr >= 2: score += 25
    elif vr >= 1.3: score += 15
    if valr >= 2: score += 25
    elif valr >= 1.3: score += 15
    if x['mfi'] >= 70: score += 25
    elif x['mfi'] >= 55: score += 15
    if x['obv'] > df['obv'].rolling(20).mean().iloc[-1]: score += 15
    if x['close'] >= x['high_20']: score += 10
    state = 'TRUNG TÍNH'
    if vr >= 1.15 and valr >= 1.15 and x['close'] > p['close'] and x['mfi'] >= 50: state = 'DÒNG TIỀN LỚN VÀO'
    if vr >= 1.15 and valr >= 1.15 and x['close'] < p['close'] and x['mfi'] <= 50: state = 'DÒNG TIỀN LỚN RÚT'
    return min(int(score),100), state

def wyckoff_vsa(df: pd.DataFrame) -> tuple[int,str,str]:
    x = df.iloc[-1]
    score = 0
    phase = 'Trading Range'
    note = 'Đang tích lũy/đi ngang, cần thêm phiên xác nhận.'
    if x['close'] > x['ma50'] > x['ma150'] and x['ret_60d'] > 10:
        score = 80; phase='Markup / Phase D'; note='Xu hướng tăng xác nhận, ưu tiên mua khi điều chỉnh hoặc breakout nền.'
    elif x['close'] > x['ma20'] and x['mfi'] > 60 and x['ret_20d'] > 5:
        score = 65; phase='Accumulation Late / SOS'; note='Có dấu hiệu cầu kiểm soát, theo dõi điểm vượt nền.'
    elif x['close'] < x['ma50'] and x['ret_60d'] < -8:
        score = 30; phase='Markdown / Weakness'; note='Xu hướng yếu, hạn chế mua mới.'
    else:
        score = 50 if x['close'] > x['ma50'] else 35
    return int(score), phase, note

def minervini(df: pd.DataFrame) -> int:
    x = df.iloc[-1]; score=0
    if x['close'] > x['ma50'] > x['ma150'] > x['ma200']: score += 35
    if len(df) > 230 and x['ma200'] > df['ma200'].iloc[-21]: score += 15
    if x['close'] >= 1.25*x['low_52w']: score += 15
    if x['close'] >= 0.75*x['high_52w']: score += 15
    if x['ret_60d'] > 10: score += 20
    return min(score,100)

def canslim(df: pd.DataFrame) -> int:
    x=df.iloc[-1]; p=df.iloc[-2]; score=0
    if x['ret_20d'] > 5: score += 20
    if x['ret_60d'] > 10: score += 20
    if x['volume'] > 1.3*x['volume_ma20'] and x['close'] > p['close']: score += 25
    if x['close'] > x['ma50']: score += 15
    if x['rsi'] >= 50: score += 10
    if x['mfi'] >= 55: score += 10
    return min(score,100)

def analyze_df(symbol: str, df: pd.DataFrame, include_fundamental: bool = True) -> dict | None:
    df = df.dropna().copy()
    if len(df) < 2:
        return None
    x = df.iloc[-1]
    tech = technical_sync(df)
    sm, flow = smart_money(df)
    wy, phase, note = wyckoff_vsa(df)
    minv = minervini(df)
    can = canslim(df)
    price = float(x['close'])
    if include_fundamental:
        fundamental = build_fundamental_row(symbol, price=price, allow_mock=True)
    else:
        fundamental = build_fast_fundamental_row(symbol, price=price)
    fundamental_score = int(fundamental.get('Fundamental Score', 0))

    # Composite mới: 25% kỹ thuật, 22% dòng tiền, 18% Wyckoff/VSA, 20% cơ bản, 15% CANSLIM/Minervini.
    composite = round(0.25*tech + 0.22*sm + 0.18*wy + 0.10*minv + 0.05*can + 0.20*fundamental_score, 1)
    prob_t5 = min(95, max(5, round(composite*0.75 + (x['ret_20d'] if not np.isnan(x['ret_20d']) else 0), 1)))
    atr = float(x['atr']) if not np.isnan(x['atr']) else price*0.03
    row = {
        'Mã': symbol, 'Giá': round(price,2), 'RSI': round(x['rsi'],1), 'MFI': round(x['mfi'],1),
        'MACD': round(x['macd'],2), 'ADX': round(x['adx'],1), '+DI>-DI': bool(x['plus_di']>x['minus_di']),
        'Vol': int(x['volume']), 'Vol/Vol20': round(x['volume']/x['volume_ma20'],2), 'GTGD/GTGD20': round(x['value']/x['value_ma20'],2),
        'Tăng 20 phiên %': round(x['ret_20d'],2), 'Tăng 60 phiên %': round(x['ret_60d'],2),
        'Technical': tech, 'Smart Money': sm, 'Wyckoff': wy, 'Minervini': minv, 'CANSLIM': can,
        'Fundamental': fundamental_score, 'Ngành': fundamental.get('Ngành', 'Khác'),
        'P/E': fundamental.get('P/E'), 'P/B': fundamental.get('P/B'), 'EPS': fundamental.get('EPS'),
        'ROE %': fundamental.get('ROE %'), 'ROA %': fundamental.get('ROA %'),
        'Tăng trưởng doanh thu %': fundamental.get('Tăng trưởng doanh thu %'),
        'Tăng trưởng LNST %': fundamental.get('Tăng trưởng LNST %'),
        'Composite': composite, 'Xác suất T+5 %': prob_t5, 'Dòng tiền': flow,
        'Pha Wyckoff': phase, 'Ghi chú Wyckoff': note,
        'Vùng mua': f'{round(price-0.5*atr,2)} - {round(price+0.3*atr,2)}',
        'Cắt lỗ': round(price-1.5*atr,2), 'Target 1': round(price+2*atr,2), 'Target 2': round(price+3.5*atr,2),
        'AI nhận xét cơ bản': fundamental.get('AI nhận xét cơ bản', ''),
        'Lý do cơ bản': fundamental.get('Lý do cơ bản', ''),
    }
    return row

def ai_comment(row: dict) -> str:
    if row['Composite'] >= 75:
        return f"{row['Mã']} đang có điểm AI cao. Technical {row['Technical']}/100, Smart Money {row['Smart Money']}/100, Wyckoff {row['Wyckoff']}/100. Ưu tiên theo dõi điểm mua trong vùng {row['Vùng mua']}."
    if row['Dòng tiền'] == 'DÒNG TIỀN LỚN VÀO':
        return f"{row['Mã']} có dấu hiệu tiền lớn vào, nhưng cần xác nhận thêm từ xu hướng và VNINDEX. Không mua đuổi khi giá tăng nóng."
    if row['Dòng tiền'] == 'DÒNG TIỀN LỚN RÚT':
        return f"{row['Mã']} có dấu hiệu tiền lớn rút. Hạn chế mua mới, ưu tiên quản trị rủi ro."
    return f"{row['Mã']} chưa đạt tiêu chuẩn ưu tiên. Chờ điểm số Composite cải thiện hoặc dòng tiền xác nhận rõ hơn."
