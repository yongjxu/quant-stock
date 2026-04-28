# -*- coding: utf-8 -*-
"""
统一价格/历史数据缓存层
- 内存 LRU + 磁盘持久化（data/price_cache/）
- 所有模块通过此层访问 yfinance，避免重复拉取
- 每个 ticker 的价格 TTL=5分钟，历史 TTL=15分钟
- 所有 yfinance 调用包裹超时保护（默认12秒）
"""
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent.parent / "data" / "price_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_PRICE_TTL   = 300     # 5 分钟（实时价格）
_HISTORY_TTL = 900     # 15 分钟（历史序列）
_MAX_MEMORY  = 500     # 内存中最多保留多少条
_YF_TIMEOUT  = 12      # yfinance 单次调用超时（秒）


class _MemCache:
    """线程安全的内存 LRU 缓存"""
    def __init__(self, maxsize: int = _MAX_MEMORY):
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._maxsize = maxsize

    def get(self, key: str):
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            val, exp = entry
            if time.time() > exp:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return val

    def set(self, key: str, val, ttl: int):
        with self._lock:
            self._data[key] = (val, time.time() + ttl)
            self._data.move_to_end(key)
            if len(self._data) > self._maxsize:
                self._data.popitem(last=False)


_mem = _MemCache()


# ── 磁盘持久化 ─────────────────────────────────────────────────────
def _disk_key(ticker: str, kind: str) -> Path:
    safe = ticker.replace(".", "_").replace("/", "_").replace("=", "_")
    return _CACHE_DIR / f"{kind}_{safe}.json"


def _disk_write(ticker: str, kind: str, payload, ttl: int):
    try:
        p = _disk_key(ticker, kind)
        obj = {"exp": time.time() + ttl, "data": payload}
        p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _disk_read(ticker: str, kind: str):
    try:
        p = _disk_key(ticker, kind)
        if not p.exists():
            return None
        obj = json.loads(p.read_text(encoding="utf-8"))
        if time.time() > obj["exp"]:
            return None
        return obj["data"]
    except Exception:
        return None


# ── 超时执行器 ──────────────────────────────────────────────────────
def _run_with_timeout(fn, timeout: int = _YF_TIMEOUT):
    result = [None]
    exc    = [None]

    def _worker():
        try:
            result[0] = fn()
        except Exception as e:
            exc[0] = e

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"yfinance 超时（{timeout}s）")
    if exc[0]:
        raise exc[0]
    return result[0]


# ── 公开 API ────────────────────────────────────────────────────────
def get_price(ticker: str, fallback: Optional[float] = None) -> Optional[float]:
    """
    获取单个 ticker 最新价格。
    命中内存缓存 → 磁盘缓存 → yfinance → fallback
    """
    key = f"px:{ticker}"

    # 1. 内存
    v = _mem.get(key)
    if v is not None:
        return v

    # 2. 磁盘
    v = _disk_read(ticker, "price")
    if v is not None:
        _mem.set(key, v, _PRICE_TTL)
        return v

    # 3. yfinance（带超时）
    try:
        def _fetch():
            import yfinance as yf
            hist = yf.Ticker(ticker).history(period="3d")
            if hist.empty:
                return None
            return float(hist["Close"].dropna().iloc[-1])

        v = _run_with_timeout(_fetch)
        if v is not None:
            _mem.set(key, v, _PRICE_TTL)
            _disk_write(ticker, "price", v, _PRICE_TTL)
            return v
    except Exception as e:
        logger.debug(f"[price_cache] get_price({ticker}) 失败: {e}")

    # 4. fallback
    return fallback


def get_prices_batch(tickers: list[str],
                     fallback: float = 0.0) -> dict[str, Optional[float]]:
    """
    批量获取多个 ticker 最新价格。
    先查缓存，剩余未命中的一次性批量拉取。
    """
    result: dict[str, Optional[float]] = {}
    miss: list[str] = []

    for t in tickers:
        v = _mem.get(f"px:{t}") or _disk_read(t, "price")
        if v is not None:
            result[t] = v
            _mem.set(f"px:{t}", v, _PRICE_TTL)
        else:
            miss.append(t)

    if miss:
        try:
            def _fetch():
                import yfinance as yf
                data = yf.download(
                    miss, period="3d", auto_adjust=True,
                    progress=False, threads=True
                )
                out = {}
                if isinstance(data.columns, pd.MultiIndex):
                    close = data["Close"] if "Close" in data.columns.get_level_values(0) else data
                else:
                    close = data[["Close"]] if "Close" in data.columns else data
                for t in miss:
                    try:
                        col = close[t] if t in close.columns else close.iloc[:, 0]
                        v = float(col.dropna().iloc[-1])
                        out[t] = v
                    except Exception:
                        out[t] = None
                return out

            batch = _run_with_timeout(_fetch, timeout=_YF_TIMEOUT * 2)
            for t, v in (batch or {}).items():
                result[t] = v if v else fallback
                if v:
                    _mem.set(f"px:{t}", v, _PRICE_TTL)
                    _disk_write(t, "price", v, _PRICE_TTL)
        except Exception as e:
            logger.warning(f"[price_cache] batch_prices 失败: {e}")
            for t in miss:
                v = _disk_read(t, "price")   # 降级：用磁盘过期缓存
                result[t] = v if v else fallback

    return result


def get_history(ticker: str,
                period: str = "3mo",
                fallback: Optional[pd.Series] = None) -> Optional[pd.Series]:
    """
    获取历史 Close 序列（pandas Series）。
    """
    key = f"hist:{ticker}:{period}"

    # 内存
    v = _mem.get(key)
    if v is not None:
        return v

    # 磁盘（序列化为 list）
    raw = _disk_read(ticker, f"hist_{period}")
    if raw is not None:
        try:
            s = pd.Series(raw["values"], index=pd.to_datetime(raw["index"]))
            _mem.set(key, s, _HISTORY_TTL)
            return s
        except Exception:
            pass

    # yfinance
    try:
        def _fetch():
            import yfinance as yf
            h = yf.Ticker(ticker).history(period=period)["Close"].dropna()
            return h

        s = _run_with_timeout(_fetch)
        if s is not None and len(s) > 0:
            _mem.set(key, s, _HISTORY_TTL)
            _disk_write(ticker, f"hist_{period}", {
                "index":  [str(i) for i in s.index],
                "values": [float(v) for v in s.values],
            }, _HISTORY_TTL)
            return s
    except Exception as e:
        logger.debug(f"[price_cache] get_history({ticker},{period}) 失败: {e}")

    return fallback


def get_histories_batch(tickers: list[str],
                        period: str = "3mo") -> dict[str, Optional[pd.Series]]:
    """批量获取历史，未命中的并发拉取"""
    result: dict[str, Optional[pd.Series]] = {}
    miss: list[str] = []

    for t in tickers:
        key = f"hist:{t}:{period}"
        v = _mem.get(key)
        if v is not None:
            result[t] = v
            continue
        raw = _disk_read(t, f"hist_{period}")
        if raw is not None:
            try:
                s = pd.Series(raw["values"], index=pd.to_datetime(raw["index"]))
                _mem.set(key, s, _HISTORY_TTL)
                result[t] = s
                continue
            except Exception:
                pass
        miss.append(t)

    if miss:
        import concurrent.futures
        def _fetch_one(ticker):
            return ticker, get_history(ticker, period)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(miss), 8)) as ex:
            futs = {ex.submit(_fetch_one, t): t for t in miss}
            for fut in concurrent.futures.as_completed(futs, timeout=_YF_TIMEOUT * 3):
                try:
                    t, s = fut.result()
                    result[t] = s
                except Exception as e:
                    t = futs[fut]
                    logger.debug(f"[price_cache] get_history({t}) 失败: {e}")
                    result[t] = None

    return result


def get_fx(pair: str, default: float = 1.0) -> float:
    """获取汇率，失败时返回 default"""
    v = get_price(pair, fallback=None)
    return v if (v and v > 0) else default


def warm_up(tickers: list[str], period: str = "3mo"):
    """预热缓存，启动时后台调用"""
    def _bg():
        logger.info(f"[price_cache] 预热 {len(tickers)} 个 ticker…")
        get_prices_batch(tickers)
        get_histories_batch(tickers, period)
        logger.info("[price_cache] 预热完成")
    t = threading.Thread(target=_bg, daemon=True)
    t.start()


def cache_stats() -> dict:
    """返回缓存统计（用于监控页面）"""
    mem_count = len(_mem._data)
    disk_files = list(_CACHE_DIR.glob("*.json"))
    valid = sum(1 for f in disk_files
                if time.time() < (json.loads(f.read_text()).get("exp", 0)
                                  if f.stat().st_size < 100_000 else 0))
    return {
        "memory_entries": mem_count,
        "disk_files":     len(disk_files),
        "disk_valid":     valid,
        "cache_dir":      str(_CACHE_DIR),
    }
