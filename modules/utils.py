# -*- coding: utf-8 -*-
"""
工具函数模块
包括：数据导出（Excel/CSV）、交易日志、股票列表持久化、预警记录
"""

import io
import os
import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)

DATA_DIR       = "data"
TRADE_LOG_F    = os.path.join(DATA_DIR, "trade_log.json")
STOCK_LIST_F   = os.path.join(DATA_DIR, "stock_list.json")
STOCK_NAMES_F  = os.path.join(DATA_DIR, "stock_names.json")   # symbol → 中文名
ALERT_LOG_F    = os.path.join(DATA_DIR, "alert_log.json")
SETTINGS_F     = os.path.join(DATA_DIR, "settings.json")

os.makedirs(DATA_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════
# 股票列表持久化
# ══════════════════════════════════════════════════════════════════

def save_stock_list(stocks: list):
    _write_json(STOCK_LIST_F, stocks)


def load_stock_list() -> list:
    return _read_json(STOCK_LIST_F, [])


def save_stock_names(name_map: dict):
    """保存 symbol→中文名 映射（增量合并）"""
    existing = _read_json(STOCK_NAMES_F, {})
    existing.update(name_map)
    _write_json(STOCK_NAMES_F, existing)


def load_stock_names() -> dict:
    """加载 symbol→中文名 映射"""
    return _read_json(STOCK_NAMES_F, {})


def get_stock_cn_name(symbol: str, fallback: str = "") -> str:
    """查询单只股票中文名，不在映射中则返回 fallback（默认为 symbol 本身）"""
    names = load_stock_names()
    return names.get(symbol, fallback or symbol)


# ══════════════════════════════════════════════════════════════════
# 交易日志
# ══════════════════════════════════════════════════════════════════

def save_trade_log(entry: dict):
    """追加一条交易日志记录（JSON + DB 双写）"""
    logs = load_trade_log()
    entry.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logs.append(entry)
    if len(logs) > 2000:
        logs = logs[-2000:]
    _write_json(TRADE_LOG_F, logs)

    try:
        from modules import db
        db.insert_trade_log(entry)
    except Exception as e:
        logger.debug(f"DB 写入 trade_log 失败（降级到 JSON）: {e}")


def load_trade_log() -> list:
    return _read_json(TRADE_LOG_F, [])


def trade_log_to_df() -> pd.DataFrame:
    logs = load_trade_log()
    if not logs:
        return pd.DataFrame()
    return pd.DataFrame(logs)


# ══════════════════════════════════════════════════════════════════
# 预警日志
# ══════════════════════════════════════════════════════════════════

def save_alert(entry: dict):
    alerts = _read_json(ALERT_LOG_F, [])
    entry.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    alerts.append(entry)
    if len(alerts) > 1000:
        alerts = alerts[-1000:]
    _write_json(ALERT_LOG_F, alerts)

    try:
        from modules import db
        db.insert_alert(
            entry.get("symbol", ""),
            entry.get("message", ""),
            entry.get("price"),
        )
    except Exception as e:
        logger.debug(f"DB 写入 alert 失败（降级到 JSON）: {e}")


def load_alerts() -> list:
    return _read_json(ALERT_LOG_F, [])


# ══════════════════════════════════════════════════════════════════
# 用户设置持久化
# ══════════════════════════════════════════════════════════════════

def save_settings(settings: dict):
    _write_json(SETTINGS_F, settings)


def load_settings() -> dict:
    return _read_json(SETTINGS_F, {})


# ══════════════════════════════════════════════════════════════════
# 数据导出
# ══════════════════════════════════════════════════════════════════

def export_excel(sheets: dict) -> bytes:
    """
    sheets: {sheet_name: DataFrame, ...}
    返回 Excel 二进制内容（用于 st.download_button）
    """
    buf = io.BytesIO()
    try:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            for name, df in sheets.items():
                if isinstance(df, pd.DataFrame) and not df.empty:
                    df.to_excel(writer, sheet_name=name[:31])
    except Exception as e:
        logger.error(f"导出 Excel 失败: {e}")
    buf.seek(0)
    return buf.read()


def export_csv(df: pd.DataFrame) -> str:
    """返回 UTF-8-BOM 的 CSV 字符串（Excel 打开中文不乱码）"""
    try:
        return df.to_csv(index=True, encoding="utf-8-sig")
    except Exception as e:
        logger.error(f"导出 CSV 失败: {e}")
        return ""


# ══════════════════════════════════════════════════════════════════
# 格式化辅助
# ══════════════════════════════════════════════════════════════════

def fmt_pct(v, decimals: int = 2, prefix: bool = True) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    sign = "+" if prefix and v > 0 else ""
    return f"{sign}{v:.{decimals}f}%"


def fmt_price(v, decimals: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"{v:,.{decimals}f}"


def fmt_vol(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if v >= 1e8:
        return f"{v/1e8:.2f}亿"
    elif v >= 1e4:
        return f"{v/1e4:.2f}万"
    return f"{v:.0f}"


def signal_color(sig: str) -> str:
    return {
        "BUY":         "#00C851",
        "SELL":        "#FF4444",
        "WATCH":       "#FFBB33",
        "HOLD":        "#33B5E5",
        "STOP_LOSS":   "#FF0000",
        "TAKE_PROFIT": "#00FF88",
    }.get(sig, "#AAAAAA")


def signal_text(sig: str) -> str:
    return {
        "BUY":         "买入",
        "SELL":        "卖出",
        "WATCH":       "观望",
        "HOLD":        "持有",
        "STOP_LOSS":   "止损",
        "TAKE_PROFIT": "止盈",
    }.get(sig, sig)


def market_type_text(mt: str) -> str:
    return {
        "UPTREND":     "上升趋势",
        "DOWNTREND":   "下降趋势",
        "OSCILLATION": "震荡行情",
        "REBOUND":     "反弹行情",
        "BREAKOUT":    "突破行情",
        "OVERSOLD":    "超跌行情",
    }.get(mt, mt)


def market_type_emoji(mt: str) -> str:
    return {
        "UPTREND":     "📈",
        "DOWNTREND":   "📉",
        "OSCILLATION": "↔️",
        "REBOUND":     "🔄",
        "BREAKOUT":    "🚀",
        "OVERSOLD":    "🔻",
    }.get(mt, "❓")


# ══════════════════════════════════════════════════════════════════
# 内部辅助
# ══════════════════════════════════════════════════════════════════

def _write_json(path: str, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    except Exception as e:
        logger.warning(f"写入 {path} 失败: {e}")


def _read_json(path: str, default):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"读取 {path} 失败: {e}")
    return default
