# -*- coding: utf-8 -*-
"""
Redis 持久化缓存层
- 股票行情数据 (DataFrame + signal + info)  TTL: 30 分钟（交易日）/ 4 小时（非交易日）
- 全局指数数据                               TTL: 10 分钟
- 个股基本信息                               TTL: 24 小时
"""
import os
import pickle
import logging
import hashlib
from datetime import datetime, time as dtime
from typing import Any, Optional

import redis

logger = logging.getLogger(__name__)

REDIS_URL  = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/")
_PREFIX    = "qstock:"
_STOCK_TTL_TRADING    = 30 * 60        # 30 min during trading hours
_STOCK_TTL_NONTRADING = 4  * 3600      # 4 h outside trading hours
_GLOBAL_TTL           = 10 * 60        # 10 min
_INFO_TTL             = 24 * 3600      # 24 h
_MAX_VALUE_BYTES       = 50 * 1024 * 1024   # 50 MB guard


def _client() -> Optional[redis.Redis]:
    """Return a connected Redis client, or None if unavailable."""
    try:
        r = redis.from_url(REDIS_URL, socket_connect_timeout=1, socket_timeout=2)
        r.ping()
        return r
    except Exception as e:
        logger.warning(f"[redis_cache] Redis 不可用: {e}")
        return None


def _is_trading_hours() -> bool:
    now = datetime.now().time()
    return (dtime(9, 25) <= now <= dtime(11, 35) or
            dtime(13, 0) <= now <= dtime(15, 5))


def _stock_ttl() -> int:
    return _STOCK_TTL_TRADING if _is_trading_hours() else _STOCK_TTL_NONTRADING


def _key(namespace: str, sym: str, extra: str = "") -> str:
    raw = f"{_PREFIX}{namespace}:{sym}"
    if extra:
        raw += f":{extra}"
    return raw


# ── 序列化 ─────────────────────────────────────────────────────────

def _serialize(obj: Any) -> bytes:
    return pickle.dumps(obj, protocol=5)


def _deserialize(data: bytes) -> Any:
    return pickle.loads(data)


# ── 股票缓存（df + signal + info 打包存储）─────────────────────────

def get_stock_cache(sym: str, interval: str = "日线") -> Optional[dict]:
    r = _client()
    if r is None:
        return None
    try:
        data = r.get(_key("stock", sym, interval))
        if data:
            return _deserialize(data)
    except Exception as e:
        logger.debug(f"[redis_cache] get_stock_cache {sym}: {e}")
    return None


def set_stock_cache(sym: str, result: dict, interval: str = "日线") -> bool:
    r = _client()
    if r is None:
        return False
    try:
        blob = _serialize(result)
        if len(blob) > _MAX_VALUE_BYTES:
            logger.warning(f"[redis_cache] {sym} 数据过大 ({len(blob)//1024}KB)，跳过缓存")
            return False
        r.setex(_key("stock", sym, interval), _stock_ttl(), blob)
        return True
    except Exception as e:
        logger.debug(f"[redis_cache] set_stock_cache {sym}: {e}")
        return False


def invalidate_stock_cache(sym: str, interval: str = "日线"):
    r = _client()
    if r is None:
        return
    try:
        r.delete(_key("stock", sym, interval))
    except Exception:
        pass


# ── 全局指数缓存 ────────────────────────────────────────────────────

def get_global_cache() -> Optional[dict]:
    r = _client()
    if r is None:
        return None
    try:
        data = r.get(_key("global", "indices"))
        if data:
            return _deserialize(data)
    except Exception as e:
        logger.debug(f"[redis_cache] get_global_cache: {e}")
    return None


def set_global_cache(gdata: dict) -> bool:
    r = _client()
    if r is None:
        return False
    try:
        r.setex(_key("global", "indices"), _GLOBAL_TTL, _serialize(gdata))
        return True
    except Exception as e:
        logger.debug(f"[redis_cache] set_global_cache: {e}")
        return False


# ── 个股基本信息缓存 ────────────────────────────────────────────────

def get_info_cache(sym: str) -> Optional[dict]:
    r = _client()
    if r is None:
        return None
    try:
        data = r.get(_key("info", sym))
        if data:
            return _deserialize(data)
    except Exception as e:
        logger.debug(f"[redis_cache] get_info_cache {sym}: {e}")
    return None


def set_info_cache(sym: str, info: dict) -> bool:
    r = _client()
    if r is None:
        return False
    try:
        r.setex(_key("info", sym), _INFO_TTL, _serialize(info))
        return True
    except Exception as e:
        logger.debug(f"[redis_cache] set_info_cache {sym}: {e}")
        return False


# ── 批量预加载（pipeline 一次性读取多个 key）──────────────────────

def mget_stock_cache(symbols: list, interval: str = "日线") -> dict:
    """Return {sym: result_dict} for all symbols found in Redis."""
    if not symbols:
        return {}
    r = _client()
    if r is None:
        return {}
    try:
        keys  = [_key("stock", s, interval) for s in symbols]
        blobs = r.mget(keys)
        out   = {}
        for sym, blob in zip(symbols, blobs):
            if blob:
                try:
                    out[sym] = _deserialize(blob)
                except Exception:
                    pass
        return out
    except Exception as e:
        logger.debug(f"[redis_cache] mget_stock_cache: {e}")
        return {}


# ── 缓存统计 ────────────────────────────────────────────────────────

def cache_stats() -> dict:
    r = _client()
    if r is None:
        return {"connected": False}
    try:
        info  = r.info("memory")
        keys  = len(r.keys(f"{_PREFIX}stock:*"))
        return {
            "connected":   True,
            "stock_keys":  keys,
            "used_memory": info.get("used_memory_human", "?"),
        }
    except Exception as e:
        return {"connected": False, "error": str(e)}


# ── 清空所有 qstock 缓存 ────────────────────────────────────────────

def flush_all() -> int:
    r = _client()
    if r is None:
        return 0
    try:
        keys = r.keys(f"{_PREFIX}*")
        if keys:
            r.delete(*keys)
        return len(keys)
    except Exception as e:
        logger.warning(f"[redis_cache] flush_all: {e}")
        return 0
