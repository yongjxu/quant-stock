# -*- coding: utf-8 -*-
"""
应用通用配置持久化 (system.db)
- KV 表：app_settings — 资金、阈值、服务商选择等非敏感配置
- API Key 存储见 api_keys.py (secrets.db)
"""
import logging
import sqlite3
from datetime import datetime
from typing import Any

from modules.hedge_system.config import DB_SYSTEM

logger = logging.getLogger(__name__)

_cache: dict[str, str] = {}
_loaded = False


def _get_conn():
    """system.db — app_settings + evolution_log"""
    conn = sqlite3.connect(str(DB_SYSTEM))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS app_settings (
            key         TEXT PRIMARY KEY,
            value       TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS evolution_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            date            TEXT NOT NULL,
            param_name      TEXT NOT NULL,
            value_from      REAL,
            value_to        REAL,
            reason          TEXT,
            win_rate        REAL,
            avg_pnl         REAL,
            evolution_count INTEGER
        )
    """)
    conn.commit()
    return conn


def _load_all() -> dict[str, str]:
    global _cache, _loaded
    try:
        conn = _get_conn()
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        conn.close()
        _cache = {r["key"]: r["value"] for r in rows}
        _loaded = True
    except Exception as e:
        logger.warning(f"[settings] 加载失败: {e}")
    return _cache


def get_setting(key: str, default: Any = None) -> str | None:
    global _loaded
    if not _loaded:
        _load_all()
    val = _cache.get(key)
    return str(default) if val is None and default is not None else val


def get_setting_float(key: str, default: float) -> float:
    v = get_setting(key)
    try:
        return float(v) if v is not None else default
    except (ValueError, TypeError):
        return default


def get_setting_int(key: str, default: int) -> int:
    v = get_setting(key)
    try:
        return int(float(v)) if v is not None else default
    except (ValueError, TypeError):
        return default


def get_setting_bool(key: str, default: bool) -> bool:
    v = get_setting(key)
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes")


def set_setting(key: str, value: Any):
    global _cache
    str_val = str(value) if value is not None else ""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn = _get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?,?,?)",
            (key, str_val, now)
        )
        conn.commit()
        conn.close()
        _cache[key] = str_val
    except Exception as e:
        logger.warning(f"[settings] set {key} 失败: {e}")


def set_settings(mapping: dict):
    """批量写入，单次事务"""
    global _cache
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn = _get_conn()
        for key, value in mapping.items():
            str_val = str(value) if value is not None else ""
            conn.execute(
                "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?,?,?)",
                (key, str_val, now)
            )
            _cache[key] = str_val
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[settings] batch set 失败: {e}")


def get_all_settings() -> dict[str, str]:
    if not _loaded:
        _load_all()
    return dict(_cache)


def invalidate_cache():
    global _loaded
    _loaded = False


# ── Key 常量 ─────────────────────────────────────────────────────
KEY_CAPITAL            = "capital"
KEY_LLM_PROVIDER       = "llm_provider"
KEY_AI_ENTRY_Z         = "ai_entry_z"
KEY_AB_Z_ENTRY         = "ab_z_entry"
KEY_ML_MIN_SCORE       = "ml_min_score"
KEY_MIN_YES_VOTES      = "min_yes_votes"
KEY_MAX_HOLD_DAYS      = "max_hold_days"
KEY_USE_WEIGHTED_VOTE  = "use_weighted_vote"
KEY_MAX_RISK_PCT       = "max_risk_pct"
KEY_MAX_LEG_PCT        = "max_leg_pct"
KEY_COST_RT            = "cost_rt"

# 保留旧常量以兼容已有代码（api_key 现在由 api_keys.py 管理）
KEY_API_KEY_ANTHROPIC  = "api_key_anthropic"   # 不再写入此模块
KEY_API_KEY_OPENAI     = "api_key_openai"       # 不再写入此模块

DEFAULTS = {
    KEY_CAPITAL:           "100000",
    KEY_LLM_PROVIDER:      "anthropic",
    KEY_AI_ENTRY_Z:        "1.5",
    KEY_AB_Z_ENTRY:        "1.2",
    KEY_ML_MIN_SCORE:      "0.55",
    KEY_MIN_YES_VOTES:     "4",
    KEY_MAX_HOLD_DAYS:     "3",
    KEY_USE_WEIGHTED_VOTE: "true",
    KEY_MAX_RISK_PCT:      "0.03",
    KEY_MAX_LEG_PCT:       "0.15",
    KEY_COST_RT:           "0.0046",
}


def ensure_defaults():
    if not _loaded:
        _load_all()
    to_write = {k: v for k, v in DEFAULTS.items() if k not in _cache}
    if to_write:
        set_settings(to_write)
        logger.info(f"[settings] 初始化 {len(to_write)} 个默认配置")
