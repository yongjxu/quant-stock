# -*- coding: utf-8 -*-
"""
期货市场 & 大宗商品分析模块
数据源：akshare（国内期货实时行情）+ yfinance（国际商品）
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ── 国内期货品种配置 ──────────────────────────────────────────
# (代码, 中文名, 交易所, 板块, A股关联板块)
DOMESTIC_FUTURES = {
    "贵金属": [
        ("AU0",  "黄金",   "shfe", "GC=F",  ["黄金珠宝", "有色金属"]),
        ("AG0",  "白银",   "shfe", "SI=F",  ["有色金属"]),
    ],
    "有色金属": [
        ("CU0",  "铜",     "shfe", "HG=F",  ["有色金属", "电力设备"]),
        ("AL0",  "铝",     "shfe", None,    ["有色金属", "汽车零部件"]),
        ("ZN0",  "锌",     "shfe", None,    ["有色金属"]),
        ("PB0",  "铅",     "shfe", None,    ["有色金属"]),
        ("NI0",  "镍",     "shfe", None,    ["有色金属", "新能源电池"]),
        ("SN0",  "锡",     "shfe", None,    ["有色金属", "半导体芯片"]),
    ],
    "黑色金属": [
        ("RB0",  "螺纹钢", "shfe", None,    ["钢铁", "建筑建材"]),
        ("HC0",  "热卷",   "shfe", None,    ["钢铁", "汽车整车"]),
        ("I0",   "铁矿石", "dce",  None,    ["钢铁", "有色金属"]),
        ("J0",   "焦炭",   "dce",  None,    ["钢铁", "煤炭"]),
        ("JM0",  "焦煤",   "dce",  None,    ["钢铁", "煤炭"]),
    ],
    "能源化工": [
        ("SC0",  "原油",   "ine",  "CL=F",  ["石油能源", "化工"]),
        ("FU0",  "燃料油", "shfe", None,    ["石油能源"]),
        ("TA0",  "PTA",   "czce", None,    ["化工"]),
        ("MA0",  "甲醇",  "czce", None,    ["化工"]),
        ("PP0",  "聚丙烯","dce",  None,    ["化工"]),
        ("V0",   "PVC",   "dce",  None,    ["化工"]),
        ("RU0",  "橡胶",  "shfe", None,    ["化工", "汽车零部件"]),
        ("BU0",  "沥青",  "shfe", None,    ["建筑建材"]),
        ("NG0",  "天然气","shfe", "NG=F",  ["石油能源"]),
    ],
    "农产品": [
        ("C0",   "玉米",   "dce",  "ZC=F",  ["农林牧渔"]),
        ("A0",   "大豆",   "dce",  "ZS=F",  ["农林牧渔"]),
        ("M0",   "豆粕",   "dce",  None,    ["农林牧渔"]),
        ("Y0",   "豆油",   "dce",  None,    ["食品饮料", "农林牧渔"]),
        ("CF0",  "棉花",   "czce", None,    ["纺织服装"]),
        ("SR0",  "白糖",   "czce", None,    ["食品饮料"]),
        ("OI0",  "菜油",   "czce", None,    ["食品饮料"]),
        ("AP0",  "苹果",   "czce", None,    ["农林牧渔"]),
    ],
}

# 国际基准商品（yfinance）
INTL_FUTURES = {
    "WTI原油":  "CL=F",
    "布伦特原油": "BZ=F",
    "天然气":   "NG=F",
    "黄金":     "GC=F",
    "白银":     "SI=F",
    "铜":       "HG=F",
    "大豆":     "ZS=F",
    "玉米":     "ZC=F",
    "小麦":     "ZW=F",
    "美元指数": "UUP",
    "标普500":  "ES=F",
    "VIX恐慌":  "^VIX",
}


# ── 国内期货实时行情 ──────────────────────────────────────────
def fetch_domestic_realtime(sector: Optional[str] = None) -> pd.DataFrame:
    """
    获取国内期货实时行情（akshare）
    sector: None=全部, 或指定板块名
    返回 DataFrame: symbol, name, sector, price, change_pct, volume, position, update_time
    """
    try:
        import akshare as ak
    except ImportError:
        return pd.DataFrame()

    sectors_to_fetch = (
        {sector: DOMESTIC_FUTURES[sector]} if sector and sector in DOMESTIC_FUTURES
        else DOMESTIC_FUTURES
    )

    rows = []
    for sec_name, items in sectors_to_fetch.items():
        for symbol, name, exchange, intl_proxy, related_sectors in items:
            try:
                df = ak.futures_zh_realtime(symbol=name)
                if df.empty:
                    continue
                main = df[df["symbol"].str.endswith("0") | df["symbol"].str.len() <= 4].head(1)
                if main.empty:
                    main = df.head(1)
                row = main.iloc[0]
                price    = float(row.get("close", 0) or row.get("trade", 0) or 0)
                pre_set  = float(row.get("prevsettlement", 0) or row.get("presettlement", 0) or 0)
                chg_pct  = ((price - pre_set) / pre_set * 100) if pre_set > 0 else 0.0
                volume   = int(row.get("volume", 0) or 0)
                position = int(row.get("position", 0) or 0)
                high     = float(row.get("high", 0) or 0)
                low      = float(row.get("low", 0) or 0)
                rows.append({
                    "symbol":          symbol,
                    "name":            name,
                    "sector":          sec_name,
                    "price":           price,
                    "prev_settlement": pre_set,
                    "change_pct":      round(chg_pct, 2),
                    "high":            high,
                    "low":             low,
                    "volume":          volume,
                    "position":        position,
                    "intl_proxy":      intl_proxy or "",
                    "related_sectors": related_sectors,
                    "update_time":     str(row.get("ticktime", "")),
                })
            except Exception as e:
                logger.debug(f"fetch domestic {name}: {e}")

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ── 国际期货行情（yfinance） ───────────────────────────────────
def fetch_intl_commodities() -> pd.DataFrame:
    rows = []
    tickers_str = " ".join(INTL_FUTURES.values())
    try:
        hist_all = yf.download(tickers_str, period="5d", interval="1d",
                               auto_adjust=True, progress=False)
        close_df = hist_all["Close"] if "Close" in hist_all else pd.DataFrame()
    except Exception:
        close_df = pd.DataFrame()

    for name, ticker in INTL_FUTURES.items():
        try:
            price, prev = 0.0, 0.0
            if not close_df.empty and ticker in close_df.columns:
                series = close_df[ticker].dropna()
                if len(series) >= 2:
                    price = float(series.iloc[-1])
                    prev  = float(series.iloc[-2])
                elif len(series) == 1:
                    price = float(series.iloc[-1])
            if price == 0:
                # fallback single ticker
                t = yf.Ticker(ticker)
                h = t.history(period="5d", interval="1d", auto_adjust=True)
                if not h.empty:
                    price = float(h["Close"].iloc[-1])
                    prev  = float(h["Close"].iloc[-2]) if len(h) > 1 else price
            chg = ((price - prev) / prev * 100) if prev > 0 else 0.0
            rows.append({
                "name":       name,
                "ticker":     ticker,
                "price":      round(price, 3),
                "prev_close": round(prev, 3),
                "change_pct": round(chg, 2),
            })
        except Exception as e:
            logger.debug(f"fetch intl {ticker}: {e}")
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ── 期货历史 K 线 ─────────────────────────────────────────────
def fetch_futures_history(symbol: str, days: int = 120) -> pd.DataFrame:
    """
    获取国内期货主力合约历史 K 线（akshare）
    symbol: 如 'RB0', 'CU0', 'AU0'
    """
    try:
        import akshare as ak
        df = ak.futures_main_sina(symbol=symbol)
        if df.empty:
            return pd.DataFrame()
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(columns={
            "日期": "date", "开盘价": "open", "最高价": "high",
            "最低价": "low", "收盘价": "close", "成交量": "volume",
        })
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").tail(days)
        for c in ["open", "high", "low", "close"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.dropna(subset=["close"]).reset_index(drop=True)
    except Exception as e:
        logger.warning(f"fetch_futures_history({symbol}) 失败: {e}")
        return pd.DataFrame()


# ── 商品综合行情快照 ──────────────────────────────────────────
def get_commodity_snapshot() -> dict:
    """
    返回所有板块的快照数据，供 Streamlit 页面使用
    {
      "domestic": DataFrame,
      "international": DataFrame,
      "summary": {...},
      "top_gainers": [...],
      "top_losers": [...],
    }
    """
    dom  = fetch_domestic_realtime()
    intl = fetch_intl_commodities()

    summary = {}
    if not dom.empty:
        summary["国内期货总品种"] = len(dom)
        summary["上涨品种"]    = int((dom["change_pct"] > 0).sum())
        summary["下跌品种"]    = int((dom["change_pct"] < 0).sum())
        summary["平均涨幅"]    = round(dom["change_pct"].mean(), 2)

    top_gainers = []
    top_losers  = []
    if not dom.empty:
        top_gainers = dom.nlargest(5, "change_pct")[["name","price","change_pct"]].to_dict("records")
        top_losers  = dom.nsmallest(5, "change_pct")[["name","price","change_pct"]].to_dict("records")

    return {
        "domestic":     dom,
        "international": intl,
        "summary":      summary,
        "top_gainers":  top_gainers,
        "top_losers":   top_losers,
    }


# ── A 股相关性映射 ────────────────────────────────────────────
def get_commodity_stock_impact(dom_df: pd.DataFrame) -> list[dict]:
    """
    根据期货涨跌，分析对 A 股相关板块的影响
    返回列表：[{sector, impact_direction, reason, commodities}, ...]
    """
    if dom_df.empty:
        return []

    sector_changes: dict[str, list] = {}
    for _, row in dom_df.iterrows():
        chg  = row["change_pct"]
        name = row["name"]
        for sec in row.get("related_sectors", []):
            sector_changes.setdefault(sec, []).append((name, chg))

    results = []
    for sector, items in sector_changes.items():
        avg_chg = sum(c for _, c in items) / len(items)
        if abs(avg_chg) < 0.3:
            continue
        commodities = [f"{n}({c:+.1f}%)" for n, c in items]
        direction   = "利好" if avg_chg > 0 else "利空"
        # 区分上下游逻辑
        upstream = ["钢铁", "化工", "有色金属", "石油能源"]
        if sector in upstream:
            reason = f"原材料成本{'上升' if avg_chg > 0 else '下降'}，对{sector}板块{'成本端压力' if avg_chg > 0 else '成本红利'}影响"
        else:
            reason = f"大宗原料价格{'上涨' if avg_chg > 0 else '下跌'}，传导至{sector}板块"
        results.append({
            "sector":    sector,
            "direction": direction,
            "avg_change": round(avg_chg, 2),
            "reason":    reason,
            "commodities": commodities,
        })

    return sorted(results, key=lambda x: abs(x["avg_change"]), reverse=True)
