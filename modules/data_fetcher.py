# -*- coding: utf-8 -*-
"""
数据获取模块
优先使用 yfinance，失败自动重试并记录错误。
支持：沪深A股、全球指数、多周期（日线/60分钟/30分钟）
"""

import os
import time
import logging
import warnings
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# 周期映射：UI选项 -> yfinance参数
INTERVAL_MAP = {
    "日线":    ("1d",  "1y"),
    "60分钟":  ("60m", "60d"),
    "30分钟":  ("30m", "60d"),
}

HISTORY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "history")


def get_stock_data(symbol: str, interval_label: str = "日线", retries: int = 3) -> pd.DataFrame:
    """
    获取股票K线数据
    symbol:         股票代码，如 600519.SS / 000858.SZ / 300750.SZ
    interval_label: 周期选项，"日线" / "60分钟" / "30分钟"
    retries:        失败重试次数
    """
    yf_interval, period = INTERVAL_MAP.get(interval_label, ("1d", "1y"))

    for attempt in range(retries):
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=yf_interval, auto_adjust=True)

            if df is None or df.empty:
                raise ValueError(f"返回空数据: {symbol}")

            # 标准化列名（全部小写）
            df.columns = [c.lower().replace(" ", "_") for c in df.columns]

            # 确保时区统一（去掉时区信息，避免比较问题）
            if hasattr(df.index, "tz") and df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            df.index = pd.to_datetime(df.index)
            df = df.sort_index()

            # 清洗数据
            df = _clean_data(df)

            if len(df) < 10:
                raise ValueError(f"有效数据不足 10 条: {symbol}")

            return df

        except Exception as e:
            logger.warning(f"[{symbol}] 第{attempt+1}次获取失败: {e}")
            if attempt < retries - 1:
                time.sleep(2)

    logger.error(f"[{symbol}] 所有重试均失败，返回空 DataFrame")
    return pd.DataFrame()


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """清洗原始数据：去空行、填NaN、过滤异常价格跳跃"""
    df = df.dropna(how="all")

    price_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
    for col in price_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 前向填充 -> 后向填充
    df = df.ffill().bfill()

    # 过滤零价和负价
    if "close" in df.columns:
        df = df[df["close"] > 0]

    # 过滤单日涨跌超 50% 的异常记录（除权情况较少出现）
    if "close" in df.columns and len(df) > 1:
        pct = df["close"].pct_change().abs()
        df = df[pct < 0.5]

    # 确保 volume 列存在
    if "volume" not in df.columns:
        df["volume"] = 0

    return df


def get_stock_data_full(symbol: str) -> pd.DataFrame:
    """
    获取股票尽可能完整的历史日线数据，供 ML 训练使用。
    优先级：
      1. data/history/{symbol}.parquet  （本地缓存，最多 5 年）
      2. yfinance period='max'           （网络获取全量）
    返回格式与 get_stock_data() 一致（标准化列名，已清洗）。
    """
    # ── 1. 尝试本地 parquet 缓存 ─────────────────────────────────
    parquet_name = symbol.replace(".", "_") + ".parquet"
    parquet_path = os.path.join(HISTORY_DIR, parquet_name)
    if os.path.exists(parquet_path):
        try:
            df = pd.read_parquet(parquet_path)
            df.columns = [c.lower().replace(" ", "_") for c in df.columns]
            if hasattr(df.index, "tz") and df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            df = _clean_data(df)
            if len(df) >= 200:
                logger.debug(f"[{symbol}] 从 parquet 加载 {len(df)} 条历史数据")
                return df
        except Exception as e:
            logger.debug(f"[{symbol}] 读取 parquet 失败: {e}")

    # ── 2. 网络获取全量历史 ──────────────────────────────────────
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="max", interval="1d", auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        df = _clean_data(df)
        logger.debug(f"[{symbol}] 从 yfinance(max) 加载 {len(df)} 条历史数据")
        return df
    except Exception as e:
        logger.warning(f"[{symbol}] get_stock_data_full 失败: {e}")
        return pd.DataFrame()


def get_global_indices() -> dict:
    """
    获取全球主要指数最新数据（带超时保护，并发拉取）
    返回 dict，key 为指数名称，value 为包含 price / change_pct 等字段的 dict
    """
    from config import GLOBAL_INDICES
    import concurrent.futures

    def _fetch_one(name, symbol):
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="5d", interval="1d")
            if df is None or df.empty or len(df) < 2:
                raise ValueError("数据不足")
            df.columns = [c.lower() for c in df.columns]
            current = float(df["close"].iloc[-1])
            prev    = float(df["close"].iloc[-2])
            chg_pct = (current - prev) / prev * 100
            return name, {
                "symbol":     symbol,
                "price":      current,
                "open":       float(df["open"].iloc[-1]),
                "high":       float(df["high"].iloc[-1]),
                "low":        float(df["low"].iloc[-1]),
                "volume":     float(df["volume"].iloc[-1]) if "volume" in df.columns else 0,
                "change_pct": round(chg_pct, 2),
                "prev_close": prev,
            }
        except Exception as e:
            logger.warning(f"[全球指数] {name}({symbol}) 获取失败: {e}")
            return name, {"symbol": symbol, "price": None, "change_pct": None,
                          "open": None, "high": None, "low": None, "volume": None}

    results = {}
    items = list(GLOBAL_INDICES.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(items), 6)) as ex:
        futs = {ex.submit(_fetch_one, n, s): n for n, s in items}
        for fut in concurrent.futures.as_completed(futs, timeout=20):
            try:
                name, data = fut.result()
                results[name] = data
            except Exception:
                n = futs[fut]
                results[n] = {"symbol": "", "price": None, "change_pct": None,
                              "open": None, "high": None, "low": None, "volume": None}
    return results


def get_stock_info(symbol: str) -> dict:
    """获取股票基本信息（名称、市值等），失败时返回默认值"""
    default = {"name": symbol, "sector": "—", "industry": "—", "market_cap": None}
    try:
        info = yf.Ticker(symbol).info
        return {
            "name":       info.get("longName") or info.get("shortName") or symbol,
            "sector":     info.get("sector", "—"),
            "industry":   info.get("industry", "—"),
            "market_cap": info.get("marketCap"),
            "pe_ratio":   info.get("trailingPE"),
            "pb_ratio":   info.get("priceToBook"),
        }
    except Exception:
        return default


def get_latest_prices(symbols: list) -> dict:
    """批量获取多只股票当日最新价格（快速接口）"""
    results = {}
    for sym in symbols:
        try:
            df = get_stock_data(sym, "日线")
            if df.empty:
                continue
            latest = df.iloc[-1]
            prev   = df.iloc[-2] if len(df) > 1 else latest
            chg    = (latest["close"] - prev["close"]) / prev["close"] * 100
            results[sym] = {
                "close":      round(float(latest["close"]), 2),
                "open":       round(float(latest["open"]),  2),
                "high":       round(float(latest["high"]),  2),
                "low":        round(float(latest["low"]),   2),
                "volume":     float(latest["volume"]),
                "change_pct": round(chg, 2),
                "date":       df.index[-1],
            }
        except Exception as e:
            logger.warning(f"[{sym}] 最新价格获取失败: {e}")
    return results


def fetch_intraday_daily_features(symbol: str, days: int = 60) -> pd.DataFrame:
    """
    获取最近 days 天的5分钟数据（via yfinance），聚合为每日尾盘/量价分布特征。
    返回 DataFrame，index 为 DatetimeIndex（日期），可直接与日线 DataFrame join。

    特征含义：
      intra_morning_ret    上午盘(09:30-11:30)涨跌幅
      intra_afternoon_ret  下午盘(13:00-15:00)涨跌幅
      intra_tail_30m_ret   尾盘30分钟(14:30-15:00)涨跌幅
      intra_tail_60m_ret   尾盘60分钟(14:00-15:00)涨跌幅
      intra_pm_vs_am       下午 - 上午涨跌差（动能转换）
      intra_tail_vol_pct   尾盘30分钟成交量占全天比例
      intra_vol_trend      后半场成交量 vs 前半场（>0 表示尾盘放量）
      intra_up_bar_ratio   全天5分线阳线占比
    """
    try:
        from datetime import time as dtime
        # yfinance 5m 最多支持近60天
        period = f"{min(days, 59)}d"
        ticker = yf.Ticker(symbol)
        df5 = ticker.history(period=period, interval="5m", auto_adjust=True)

        if df5 is None or df5.empty:
            return pd.DataFrame()

        df5.columns = [c.lower() for c in df5.columns]
        if hasattr(df5.index, "tz") and df5.index.tz is not None:
            df5.index = df5.index.tz_localize(None)

        df5["date"] = df5.index.normalize()
        df5["t"]    = pd.to_datetime(df5.index).time

        records = []
        for date, grp in df5.groupby("date"):
            grp = grp.sort_index().reset_index(drop=True)
            if len(grp) < 10:
                continue

            total_vol = grp["volume"].sum()
            morning   = grp[grp["t"] <= dtime(11, 30)]
            afternoon = grp[grp["t"] >= dtime(13, 0)]
            tail_30m  = grp[grp["t"] >= dtime(14, 30)]
            tail_60m  = grp[grp["t"] >= dtime(14, 0)]

            def _ret(g):
                if len(g) < 2:
                    return 0.0
                c0 = g["close"].iloc[0]
                return float((g["close"].iloc[-1] - c0) / c0) if c0 else 0.0

            mid = len(grp) // 2
            vol_avg   = grp["volume"].mean()
            vol_trend = float(
                (grp["volume"].iloc[mid:].mean() - grp["volume"].iloc[:mid].mean())
                / (vol_avg + 1e-9)
            )

            records.append({
                "date":                pd.Timestamp(date),
                "intra_morning_ret":   _ret(morning),
                "intra_afternoon_ret": _ret(afternoon),
                "intra_tail_30m_ret":  _ret(tail_30m),
                "intra_tail_60m_ret":  _ret(tail_60m),
                "intra_pm_vs_am":      _ret(afternoon) - _ret(morning),
                "intra_tail_vol_pct":  float(tail_30m["volume"].sum() / total_vol) if total_vol > 0 else 0.0,
                "intra_vol_trend":     vol_trend,
                "intra_up_bar_ratio":  float((grp["close"].diff() > 0).sum() / len(grp)),
            })

        if not records:
            return pd.DataFrame()

        result = pd.DataFrame(records).set_index("date")
        result.index = pd.DatetimeIndex(result.index)
        return result

    except Exception as e:
        logger.debug(f"[{symbol}] 5分线特征获取失败: {e}")
        return pd.DataFrame()
