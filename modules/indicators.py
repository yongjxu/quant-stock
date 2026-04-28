# -*- coding: utf-8 -*-
"""
技术指标计算模块
纯 Pandas/Numpy 实现，无需 TA-Lib C 库，跨平台兼容
包含：MA / EMA / MACD / BOLL / KDJ / RSI / CCI / OBV / 成交量指标
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """一次性计算所有技术指标，返回含指标列的 DataFrame"""
    if df.empty or len(df) < 10:
        return df

    df = df.copy()

    try:
        df = _moving_averages(df)
        df = _macd(df)
        df = _bollinger_bands(df)
        df = _kdj(df)
        df = _rsi(df)
        df = _cci(df)
        df = _obv(df)
        df = _volume_indicators(df)
        df = _price_features(df)
    except Exception as e:
        logger.error(f"指标计算出错: {e}")

    return df


# ─────────────────────────────────────────────
# 移动均线
# ─────────────────────────────────────────────
def _moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    for n in [5, 10, 20, 60, 120]:
        df[f"ma{n}"] = c.rolling(n).mean()

    # EMA
    df["ema12"] = c.ewm(span=12, adjust=False).mean()
    df["ema26"] = c.ewm(span=26, adjust=False).mean()

    # DMA（差分移动平均，趋势确认辅助）
    df["dma"] = df["ema12"] - df["ema26"]

    return df


# ─────────────────────────────────────────────
# MACD (DIF / DEA / MACD柱)
# ─────────────────────────────────────────────
def _macd(df: pd.DataFrame) -> pd.DataFrame:
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()

    df["macd"]       = ema12 - ema26                                      # DIF
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()       # DEA
    df["macd_hist"]  = (df["macd"] - df["macd_signal"]) * 2               # MACD柱

    # 金叉 / 死叉标记
    df["macd_cross_up"]   = ((df["macd"] > df["macd_signal"]) &
                             (df["macd"].shift(1) <= df["macd_signal"].shift(1))).astype(int)
    df["macd_cross_down"] = ((df["macd"] < df["macd_signal"]) &
                             (df["macd"].shift(1) >= df["macd_signal"].shift(1))).astype(int)
    return df


# ─────────────────────────────────────────────
# 布林带 BOLL(20, 2, 2)
# ─────────────────────────────────────────────
def _bollinger_bands(df: pd.DataFrame, period: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    mid = df["close"].rolling(period).mean()
    std = df["close"].rolling(period).std()

    df["boll_upper"] = mid + n_std * std
    df["boll_mid"]   = mid
    df["boll_lower"] = mid - n_std * std

    boll_range = df["boll_upper"] - df["boll_lower"]
    df["boll_width"] = boll_range / mid
    df["boll_pct_b"] = (df["close"] - df["boll_lower"]) / boll_range.replace(0, np.nan)

    return df


# ─────────────────────────────────────────────
# KDJ(9, 3, 3)
# ─────────────────────────────────────────────
def _kdj(df: pd.DataFrame, period: int = 9) -> pd.DataFrame:
    low_min  = df["low"].rolling(period).min()
    high_max = df["high"].rolling(period).max()

    denom = (high_max - low_min).replace(0, np.nan)
    rsv = (df["close"] - low_min) / denom * 100
    rsv = rsv.fillna(50)

    k = rsv.ewm(com=2, adjust=False).mean()   # α = 1/3
    d = k.ewm(com=2, adjust=False).mean()

    df["kdj_k"] = k
    df["kdj_d"] = d
    df["kdj_j"] = 3 * k - 2 * d

    return df


# ─────────────────────────────────────────────
# RSI(6) 和 RSI(14)
# ─────────────────────────────────────────────
def _rsi(df: pd.DataFrame) -> pd.DataFrame:
    delta = df["close"].diff()

    for period in [6, 14]:
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs   = gain / loss.replace(0, np.nan)
        df[f"rsi{period}"] = 100 - 100 / (1 + rs)

    return df


# ─────────────────────────────────────────────
# CCI(14)
# ─────────────────────────────────────────────
def _cci(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    tp  = (df["high"] + df["low"] + df["close"]) / 3
    ma  = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    df["cci"] = (tp - ma) / (0.015 * mad.replace(0, np.nan))
    return df


# ─────────────────────────────────────────────
# OBV（能量潮）
# ─────────────────────────────────────────────
def _obv(df: pd.DataFrame) -> pd.DataFrame:
    direction = np.sign(df["close"].diff().fillna(0))
    df["obv"]    = (direction * df["volume"]).cumsum()
    df["obv_ma"] = df["obv"].rolling(5).mean()
    return df


# ─────────────────────────────────────────────
# 成交量指标
# ─────────────────────────────────────────────
def _volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["vol_ma5"]   = df["volume"].rolling(5).mean()
    df["vol_ma10"]  = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma5"].replace(0, np.nan)  # 量比

    # 成交额估算（无 amount 列时）
    if "amount" not in df.columns:
        df["amount"] = df["close"] * df["volume"]

    return df


# ─────────────────────────────────────────────
# 价格派生特征（供策略模块使用）
# ─────────────────────────────────────────────
def _price_features(df: pd.DataFrame) -> pd.DataFrame:
    # 实体比（收阳/收阴）
    df["body_pct"] = (df["close"] - df["open"]) / df["open"]
    df["is_bull"]  = (df["close"] > df["open"]).astype(int)

    # 真实波幅 ATR(14)
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"]  - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()

    return df


# ─────────────────────────────────────────────
# 支撑位 / 压力位计算（供策略使用）
# ─────────────────────────────────────────────
def get_support_resistance(df: pd.DataFrame) -> dict:
    """返回近期关键支撑位与压力位"""
    if df.empty:
        return {}

    current = float(df["close"].iloc[-1])

    def safe_val(series):
        v = series.iloc[-1]
        return float(v) if not pd.isna(v) else None

    return {
        "current":        current,
        "resistance_20d": safe_val(df["high"].rolling(20).max()),
        "resistance_60d": safe_val(df["high"].rolling(60).max()) if len(df) >= 60 else None,
        "support_20d":    safe_val(df["low"].rolling(20).min()),
        "support_60d":    safe_val(df["low"].rolling(60).min()) if len(df) >= 60 else None,
        "ma20":           safe_val(df["ma20"]) if "ma20" in df.columns else None,
        "ma60":           safe_val(df["ma60"]) if "ma60" in df.columns else None,
    }
