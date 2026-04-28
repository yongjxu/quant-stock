# -*- coding: utf-8 -*-
"""
API Key 持久化模块（独立 secrets.db，与业务数据隔离）
- 表：api_keys (provider, api_key, key_hint, created_at, updated_at)
- 读写接口：get_api_key / set_api_key / list_providers / delete_api_key
- 内存缓存：进程内缓存，避免频繁打开 DB
"""
import logging
import sqlite3
from datetime import datetime

from modules.hedge_system.config import DB_SECRETS

logger = logging.getLogger(__name__)

_cache: dict[str, str] = {}   # {provider: api_key}
_loaded = False

PROVIDERS = ("anthropic", "openai")


def _get_conn():
    conn = sqlite3.connect(str(DB_SECRETS))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS api_keys (
            provider    TEXT PRIMARY KEY,
            api_key     TEXT NOT NULL DEFAULT '',
            key_hint    TEXT NOT NULL DEFAULT '',   -- 末4位，用于界面展示
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def _load_all():
    global _cache, _loaded
    try:
        conn = _get_conn()
        rows = conn.execute("SELECT provider, api_key FROM api_keys").fetchall()
        conn.close()
        _cache = {r["provider"]: r["api_key"] for r in rows}
        _loaded = True
    except Exception as e:
        logger.warning(f"[apikeys] 加载失败: {e}")


def get_api_key(provider: str) -> str:
    """读取指定服务商的 API Key，不存在返回空字符串"""
    global _loaded
    if not _loaded:
        _load_all()
    return _cache.get(provider, "")


def set_api_key(provider: str, api_key: str):
    """写入/更新 API Key"""
    global _cache
    now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    hint = api_key[-4:] if len(api_key) >= 4 else "****"
    try:
        conn = _get_conn()
        existing = conn.execute(
            "SELECT created_at FROM api_keys WHERE provider=?", (provider,)
        ).fetchone()
        created_at = existing["created_at"] if existing else now
        conn.execute("""
            INSERT OR REPLACE INTO api_keys (provider, api_key, key_hint, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)""",
            (provider, api_key, hint, created_at, now)
        )
        conn.commit()
        conn.close()
        _cache[provider] = api_key
        logger.info(f"[apikeys] 已保存 {provider} API Key (hint: ...{hint})")
    except Exception as e:
        logger.warning(f"[apikeys] set_api_key {provider} 失败: {e}")


def delete_api_key(provider: str):
    """删除指定服务商的 API Key"""
    global _cache
    try:
        conn = _get_conn()
        conn.execute("DELETE FROM api_keys WHERE provider=?", (provider,))
        conn.commit()
        conn.close()
        _cache.pop(provider, None)
    except Exception as e:
        logger.warning(f"[apikeys] delete {provider} 失败: {e}")


def list_providers() -> list[dict]:
    """
    列出已保存的服务商信息（不返回明文 Key）。
    返回: [{provider, key_hint, updated_at}, ...]
    """
    if not _loaded:
        _load_all()
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT provider, key_hint, updated_at FROM api_keys ORDER BY provider"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def invalidate_cache():
    global _loaded
    _loaded = False
