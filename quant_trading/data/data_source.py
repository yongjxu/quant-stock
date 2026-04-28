# -*- coding: utf-8 -*-
"""
多数据源行情抓取（新浪 / 东方财富 / Tushare）
按配置优先级依次尝试，失败自动切换下一个源。
"""
import os
from typing import Optional

import requests

from core.logger import get_logger
from data.kv_cache import get_cache

log  = get_logger("data_source")
_cache = get_cache()

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "http://finance.sina.com.cn",
}
_TIMEOUT = 5


# ══════════════════════════════════════════════════════════════
# 新浪财经实时行情
# ══════════════════════════════════════════════════════════════
def _fetch_sina(symbols: list[str]) -> dict[str, dict]:
    """
    支持沪深 A 股（sh/sz 前缀）+ 港股（hk 前缀）+ 指数（s_sh/s_sz）
    symbols 格式：['sh511990', 'sz131810', 'hk00941']
    """
    query = ",".join(symbols)
    url   = f"http://hq.sinajs.cn/list={query}"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=_TIMEOUT)
        resp.encoding = "gbk"
        result = {}
        for line in resp.text.strip().split("\n"):
            if not line or "=" not in line:
                continue
            key  = line.split("=")[0].split("_")[-1].strip()
            body = line.split('"')[1]
            if not body:
                continue
            parts = body.split(",")
            # 普通股票/ETF: parts[0]=名称, [1]=今开, [2]=昨收, [3]=现价 ...
            # 指数: parts[0]=名称, [1]=现价, [2]=涨跌, [3]=涨跌%
            try:
                result[key] = {
                    "name":    parts[0],
                    "price":   float(parts[3]) if len(parts) > 3 and parts[3] else float(parts[1]),
                    "open":    float(parts[1])  if len(parts) > 1 else 0,
                    "prev_close": float(parts[2]) if len(parts) > 2 else 0,
                    "high":    float(parts[4])  if len(parts) > 4 else 0,
                    "low":     float(parts[5])  if len(parts) > 5 else 0,
                    "volume":  float(parts[8])  if len(parts) > 8 else 0,
                    "amount":  float(parts[9])  if len(parts) > 9 else 0,
                }
            except (ValueError, IndexError):
                continue
        return result
    except Exception as e:
        log.warning("sina_fetch_fail", symbols=symbols[:3], error=str(e))
        return {}


# ══════════════════════════════════════════════════════════════
# 东方财富实时行情（单只）
# ══════════════════════════════════════════════════════════════
def _em_secid(symbol: str) -> str:
    """证券代码 → 东方财富 secid（1.600xxx / 0.000xxx）"""
    code = symbol.replace(".SS", "").replace(".SZ", "").replace(".HK", "")
    if symbol.endswith(".SS") or symbol.startswith("6") or symbol.startswith("5"):
        return f"1.{code}"
    return f"0.{code}"


def _fetch_eastmoney(symbol: str) -> Optional[dict]:
    secid = _em_secid(symbol)
    url   = (
        "https://push2.eastmoney.com/api/qt/stock/get"
        f"?secid={secid}&fields=f43,f57,f58,f170,f171,f116,f117,f168,f169,f84,f85"
    )
    try:
        resp = requests.get(url, timeout=_TIMEOUT).json()
        d    = resp.get("data", {})
        if not d:
            return None
        price = d.get("f43", 0) / 100  # 单位：分→元
        return {
            "name":       d.get("f58", ""),
            "price":      price,
            "open":       d.get("f46", 0) / 100,
            "prev_close": d.get("f60", 0) / 100,
            "high":       d.get("f44", 0) / 100,
            "low":        d.get("f45", 0) / 100,
            "volume":     d.get("f47", 0),
            "amount":     d.get("f48", 0) / 10,
        }
    except Exception as e:
        log.debug("em_fetch_fail", symbol=symbol, error=str(e))
        return None


# ══════════════════════════════════════════════════════════════
# ETF IOPV（指示性净值）
# ══════════════════════════════════════════════════════════════
def fetch_iopv(etf_code: str) -> Optional[float]:
    """
    从东方财富抓取 ETF 实时 IOPV（仅 T 日盘中有效）。
    返回 None 表示无 IOPV 数据（QDII ETF 当日净值 T+1 公布）。
    """
    cache_key = f"iopv:{etf_code}"
    cached = _cache.get(cache_key)
    if cached is not None:
        return cached

    code = etf_code.replace(".SS", "").replace(".SZ", "")
    url  = (
        "https://push2.eastmoney.com/api/qt/stock/get"
        f"?secid={'1' if 'SS' in etf_code else '0'}.{code}"
        "&fields=f43,f116,f117,f19"
    )
    try:
        resp = requests.get(url, timeout=_TIMEOUT).json()
        iopv = resp.get("data", {}).get("f19")  # f19 = IOPV
        if iopv:
            val = iopv / 10000
            _cache.set(cache_key, val, ttl=10)
            return val
    except Exception:
        pass
    return None


# ══════════════════════════════════════════════════════════════
# 统一行情接口
# ══════════════════════════════════════════════════════════════
def get_quote(symbol: str, ttl: int = 3) -> Optional[dict]:
    """
    获取单只证券最新行情（带缓存）。
    symbol 格式：511990.SS / 131810.SZ / 159632.SZ
    """
    key = f"q:{symbol}"
    cached = _cache.get(key)
    if cached:
        return cached

    # 转换为新浪格式
    code   = symbol.replace(".SS", "").replace(".SZ", "")
    prefix = "sh" if symbol.endswith(".SS") else "sz"
    sina_syms = [f"{prefix}{code}"]

    data = _fetch_sina(sina_syms)
    if data:
        q = data.get(f"{prefix}{code}") or next(iter(data.values()), None)
        if q and q.get("price", 0) > 0:
            _cache.set(key, q, ttl=ttl)
            return q

    # 降级：东方财富
    q = _fetch_eastmoney(symbol)
    if q and q.get("price", 0) > 0:
        _cache.set(key, q, ttl=ttl)
        return q

    return None


def get_quotes_batch(symbols: list[str], ttl: int = 3) -> dict[str, dict]:
    """批量获取行情（尽量用新浪批量接口，减少请求次数）"""
    result    = {}
    need_fetch = []

    for sym in symbols:
        cached = _cache.get(f"q:{sym}")
        if cached:
            result[sym] = cached
        else:
            need_fetch.append(sym)

    if need_fetch:
        sina_map = {}
        for sym in need_fetch:
            code   = sym.replace(".SS", "").replace(".SZ", "")
            prefix = "sh" if sym.endswith(".SS") else "sz"
            sina_map[f"{prefix}{code}"] = sym

        raw = _fetch_sina(list(sina_map.keys()))
        for sina_code, sym in sina_map.items():
            q = raw.get(sina_code)
            if q and q.get("price", 0) > 0:
                result[sym] = q
                _cache.set(f"q:{sym}", q, ttl=ttl)

    return result
