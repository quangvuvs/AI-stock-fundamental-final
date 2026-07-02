from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd


SECTOR_MAP = {
    # Ngân hàng
    "VCB": "Ngân hàng", "BID": "Ngân hàng", "CTG": "Ngân hàng", "TCB": "Ngân hàng", "MBB": "Ngân hàng",
    "ACB": "Ngân hàng", "VPB": "Ngân hàng", "HDB": "Ngân hàng", "STB": "Ngân hàng", "SHB": "Ngân hàng",
    "LPB": "Ngân hàng", "EIB": "Ngân hàng", "MSB": "Ngân hàng", "OCB": "Ngân hàng",
    # Công nghệ
    "FPT": "Công nghệ", "CMG": "Công nghệ", "ELC": "Công nghệ", "FOX": "Công nghệ",
    # Thép
    "HPG": "Thép", "HSG": "Thép", "NKG": "Thép", "TLH": "Thép", "SMC": "Thép",
    # Bất động sản
    "VHM": "Bất động sản", "VIC": "Bất động sản", "VRE": "Bất động sản", "NVL": "Bất động sản",
    "KDH": "Bất động sản", "NLG": "Bất động sản", "DXG": "Bất động sản", "PDR": "Bất động sản", "DIG": "Bất động sản",
    # Chứng khoán
    "SSI": "Chứng khoán", "VND": "Chứng khoán", "VCI": "Chứng khoán", "HCM": "Chứng khoán", "SHS": "Chứng khoán",
    "MBS": "Chứng khoán", "FTS": "Chứng khoán", "BSI": "Chứng khoán", "CTS": "Chứng khoán",
    # Bán lẻ
    "MWG": "Bán lẻ", "DGW": "Bán lẻ", "FRT": "Bán lẻ", "PNJ": "Bán lẻ", "PET": "Bán lẻ",
    # Dầu khí
    "GAS": "Dầu khí", "PLX": "Dầu khí", "POW": "Điện", "PVD": "Dầu khí", "PVS": "Dầu khí", "BSR": "Dầu khí", "OIL": "Dầu khí",
    # Hóa chất/phân bón
    "DGC": "Hóa chất", "DCM": "Phân bón", "DPM": "Phân bón", "CSV": "Hóa chất", "LAS": "Phân bón",
    # Tiêu dùng
    "VNM": "Tiêu dùng", "SAB": "Tiêu dùng", "MSN": "Tiêu dùng", "DBC": "Nông nghiệp", "BAF": "Nông nghiệp",
}

SECTOR_BENCHMARKS = {
    "Ngân hàng": {"pe_good": 9, "pb_good": 1.4, "roe_good": 16, "de_good": 10},
    "Công nghệ": {"pe_good": 22, "pb_good": 4.5, "roe_good": 20, "de_good": 1.5},
    "Thép": {"pe_good": 14, "pb_good": 1.6, "roe_good": 14, "de_good": 1.8},
    "Bất động sản": {"pe_good": 16, "pb_good": 1.8, "roe_good": 12, "de_good": 2.0},
    "Chứng khoán": {"pe_good": 14, "pb_good": 1.8, "roe_good": 14, "de_good": 2.0},
    "Bán lẻ": {"pe_good": 18, "pb_good": 3.2, "roe_good": 18, "de_good": 2.0},
    "Dầu khí": {"pe_good": 13, "pb_good": 1.6, "roe_good": 13, "de_good": 1.5},
    "Điện": {"pe_good": 13, "pb_good": 1.5, "roe_good": 12, "de_good": 1.5},
    "Hóa chất": {"pe_good": 13, "pb_good": 2.0, "roe_good": 16, "de_good": 1.5},
    "Phân bón": {"pe_good": 12, "pb_good": 1.6, "roe_good": 14, "de_good": 1.3},
    "Tiêu dùng": {"pe_good": 18, "pb_good": 3.5, "roe_good": 18, "de_good": 1.5},
    "Nông nghiệp": {"pe_good": 12, "pb_good": 1.5, "roe_good": 12, "de_good": 1.8},
    "Khác": {"pe_good": 14, "pb_good": 1.8, "roe_good": 14, "de_good": 1.8},
}


def _num(x, default=np.nan):
    try:
        if x is None:
            return default
        if isinstance(x, str):
            x = x.replace(",", "").replace("%", "").strip()
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _stable_rng(symbol: str) -> np.random.Generator:
    return np.random.default_rng(abs(hash(symbol.upper())) % (2**32))


def _sector(symbol: str) -> str:
    return SECTOR_MAP.get(symbol.upper(), "Khác")


def _mock_fundamental(symbol: str, price: float | None = None) -> dict:
    """Fallback ổn định để app luôn có dữ liệu demo khi nguồn online thiếu dữ liệu."""
    symbol = symbol.upper()
    sector = _sector(symbol)
    bench = SECTOR_BENCHMARKS.get(sector, SECTOR_BENCHMARKS["Khác"])
    rng = _stable_rng(symbol)

    pe = max(3.5, rng.normal(bench["pe_good"] * 1.05, bench["pe_good"] * 0.35))
    pb = max(0.4, rng.normal(bench["pb_good"] * 1.05, bench["pb_good"] * 0.32))
    roe = max(0, rng.normal(bench["roe_good"] * 0.95, 6.0))
    roa = max(0, roe / rng.uniform(4.0, 12.0) if sector == "Ngân hàng" else roe / rng.uniform(1.7, 3.5))
    debt_equity = max(0.05, rng.normal(bench["de_good"] * 0.8, bench["de_good"] * 0.35))
    revenue_growth = rng.normal(10, 13)
    profit_growth = rng.normal(12, 18)
    gross_margin = max(2, min(65, rng.normal(22, 10)))
    net_margin = max(1, min(45, rng.normal(12, 7)))
    eps = (price or rng.uniform(15, 80)) / pe * 1000

    return {
        "Mã": symbol,
        "Ngành": sector,
        "Nguồn dữ liệu": "Mô phỏng/ước tính khi thiếu dữ liệu online",
        "P/E": round(pe, 2),
        "P/B": round(pb, 2),
        "EPS": round(eps, 0),
        "ROE %": round(roe, 2),
        "ROA %": round(roa, 2),
        "Nợ/Vốn chủ": round(debt_equity, 2),
        "Tăng trưởng doanh thu %": round(revenue_growth, 2),
        "Tăng trưởng LNST %": round(profit_growth, 2),
        "Biên lợi nhuận gộp %": round(gross_margin, 2),
        "Biên lợi nhuận ròng %": round(net_margin, 2),
    }


def _try_vnstock_fundamental(symbol: str) -> dict | None:
    """Cố gắng lấy dữ liệu cơ bản từ vnstock. API vnstock thay đổi theo phiên bản nên hàm này rất phòng thủ."""
    symbol = symbol.upper()
    try:
        from vnstock import Vnstock
        stock = Vnstock().stock(symbol=symbol, source="VCI")
        frames = []
        # Một số phiên bản có stock.finance.ratio(), một số khác có company/profile.
        for attr_chain in [
            ("finance", "ratio"),
            ("finance", "income_statement"),
            ("finance", "balance_sheet"),
        ]:
            obj = stock
            ok = True
            for attr in attr_chain:
                obj = getattr(obj, attr, None)
                if obj is None:
                    ok = False
                    break
            if ok and callable(obj):
                try:
                    df = obj(period="year", lang="vi")
                except TypeError:
                    try:
                        df = obj(period="year")
                    except TypeError:
                        df = obj()
                if isinstance(df, pd.DataFrame) and not df.empty:
                    frames.append(df)

        # Vì tên cột khác nhau theo phiên bản, chỉ mapping các cột phổ biến nếu tìm thấy.
        data = {"Mã": symbol, "Ngành": _sector(symbol), "Nguồn dữ liệu": "vnstock nếu khả dụng, thiếu thì bổ sung ước tính"}
        joined = pd.concat(frames, axis=1) if frames else pd.DataFrame()
        cols = {str(c).lower(): c for c in joined.columns}

        def find(*names):
            for name in names:
                for lc, orig in cols.items():
                    if name.lower() in lc:
                        series = joined[orig].dropna()
                        if len(series):
                            return _num(series.iloc[-1])
            return np.nan

        data.update({
            "P/E": find("p/e", "pe"),
            "P/B": find("p/b", "pb"),
            "EPS": find("eps"),
            "ROE %": find("roe"),
            "ROA %": find("roa"),
            "Nợ/Vốn chủ": find("debt", "nợ"),
            "Tăng trưởng doanh thu %": find("revenue growth", "doanh thu"),
            "Tăng trưởng LNST %": find("profit growth", "lợi nhuận"),
            "Biên lợi nhuận gộp %": find("gross margin", "gộp"),
            "Biên lợi nhuận ròng %": find("net margin", "ròng"),
        })
        if any(not np.isnan(_num(v)) for k, v in data.items() if k not in ["Mã", "Ngành", "Nguồn dữ liệu"]):
            return data
        return None
    except Exception:
        return None


@lru_cache(maxsize=4096)
def get_fundamental_data(symbol: str, price: float | None = None, allow_mock: bool = True) -> dict:
    online = _try_vnstock_fundamental(symbol)
    fallback = _mock_fundamental(symbol, price)
    if online is None:
        return fallback if allow_mock else {"Mã": symbol.upper(), "Ngành": _sector(symbol), "Nguồn dữ liệu": "Không lấy được dữ liệu"}
    # Bổ sung những trường online bị thiếu bằng ước tính để dashboard không trống.
    merged = fallback.copy()
    merged.update({k: v for k, v in online.items() if k in ["Mã", "Ngành", "Nguồn dữ liệu"] or not np.isnan(_num(v))})
    return merged


def fundamental_score(data: dict) -> tuple[int, list[str]]:
    sector = data.get("Ngành", "Khác")
    bench = SECTOR_BENCHMARKS.get(sector, SECTOR_BENCHMARKS["Khác"])
    pe = _num(data.get("P/E"))
    pb = _num(data.get("P/B"))
    roe = _num(data.get("ROE %"))
    roa = _num(data.get("ROA %"))
    de = _num(data.get("Nợ/Vốn chủ"))
    rev_g = _num(data.get("Tăng trưởng doanh thu %"))
    prof_g = _num(data.get("Tăng trưởng LNST %"))
    net_margin = _num(data.get("Biên lợi nhuận ròng %"))

    score = 0
    reasons: list[str] = []

    if pe > 0 and pe <= bench["pe_good"]:
        score += 18; reasons.append("P/E hợp lý so với ngành")
    elif pe > 0 and pe <= bench["pe_good"] * 1.5:
        score += 10; reasons.append("P/E ở mức chấp nhận")
    else:
        reasons.append("P/E chưa hấp dẫn hoặc thiếu dữ liệu")

    if pb > 0 and pb <= bench["pb_good"]:
        score += 14; reasons.append("P/B tương đối hợp lý")
    elif pb > 0 and pb <= bench["pb_good"] * 1.5:
        score += 8; reasons.append("P/B chưa quá cao")

    if roe >= bench["roe_good"]:
        score += 22; reasons.append("ROE tốt")
    elif roe >= bench["roe_good"] * 0.7:
        score += 12; reasons.append("ROE trung bình khá")

    if roa >= 5 or (sector == "Ngân hàng" and roa >= 1.2):
        score += 10; reasons.append("ROA ổn")

    if de > 0 and de <= bench["de_good"]:
        score += 12; reasons.append("Đòn bẩy tài chính trong vùng kiểm soát")
    elif de > bench["de_good"] * 1.5:
        reasons.append("Đòn bẩy tài chính cao")

    if rev_g >= 10:
        score += 10; reasons.append("Doanh thu tăng trưởng tốt")
    elif rev_g >= 0:
        score += 5; reasons.append("Doanh thu vẫn tăng trưởng")

    if prof_g >= 10:
        score += 10; reasons.append("Lợi nhuận tăng trưởng tốt")
    elif prof_g >= 0:
        score += 5; reasons.append("Lợi nhuận vẫn tăng trưởng")

    if net_margin >= 10:
        score += 4; reasons.append("Biên lợi nhuận ròng khá")

    return min(int(score), 100), reasons


def fundamental_comment(data: dict, score: int, reasons: list[str]) -> str:
    symbol = data.get("Mã", "")
    sector = data.get("Ngành", "")
    src = data.get("Nguồn dữ liệu", "")
    if score >= 75:
        verdict = "nền tảng cơ bản tốt, có thể ưu tiên theo dõi khi kỹ thuật và dòng tiền đồng thuận"
    elif score >= 55:
        verdict = "nền tảng cơ bản ở mức khá, cần kết hợp thêm xu hướng ngành và dòng tiền"
    elif score >= 35:
        verdict = "cơ bản trung bình, chỉ nên ưu tiên nếu có câu chuyện tăng trưởng hoặc dòng tiền mạnh"
    else:
        verdict = "cơ bản chưa hấp dẫn, cần thận trọng khi mua mới"
    reason_text = "; ".join(reasons[:4]) if reasons else "chưa đủ dữ liệu để giải thích sâu"
    return f"{symbol} thuộc nhóm {sector}: {verdict}. Lý do chính: {reason_text}. Nguồn: {src}."


def build_fundamental_row(symbol: str, price: float | None = None, allow_mock: bool = True) -> dict:
    data = get_fundamental_data(symbol, price, allow_mock)
    score, reasons = fundamental_score(data)
    row = data.copy()
    row["Fundamental Score"] = score
    row["AI nhận xét cơ bản"] = fundamental_comment(data, score, reasons)
    row["Lý do cơ bản"] = " | ".join(reasons)
    return row
