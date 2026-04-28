# -*- coding: utf-8 -*-
"""
模拟交易（Paper Trading）模块
- 支持手动开仓 / AI决策开仓
- 实时拉取价格计算浮动盈亏
- 手动平仓 / 自动触达止盈止损
- 完整绩效统计
"""
import json
import logging
import sqlite3
import uuid
from datetime import date, datetime
from typing import Optional

import pandas as pd
import yfinance as yf

from modules.hedge_system.config import DB_TRADES, get_config
DB_FILE = DB_TRADES   # 向后兼容

logger = logging.getLogger(__name__)

_COST_RT = 0.0046   # 双边成本：佣金+印花税+滑点


def _get_conn():
    """trades.db — paper_trades"""
    conn = sqlite3.connect(str(DB_TRADES))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS paper_trades (
            trade_id        TEXT PRIMARY KEY,
            date_open       TEXT NOT NULL,
            date_close      TEXT,
            pair_name       TEXT NOT NULL,
            direction       TEXT NOT NULL,    -- "做多A做空B" 等
            long_sym        TEXT NOT NULL,
            short_sym       TEXT NOT NULL,
            entry_price_long  REAL NOT NULL,
            entry_price_short REAL NOT NULL,
            exit_price_long   REAL,
            exit_price_short  REAL,
            size_cny        REAL NOT NULL,    -- 单腿仓位（元）
            stop_loss_pct   REAL NOT NULL,
            take_profit_pct REAL NOT NULL,
            pnl_pct         REAL,             -- 结算后填入
            exit_reason     TEXT,
            hold_days       INTEGER,
            note            TEXT,
            status          TEXT DEFAULT 'open'  -- open|closed
        )
    """)
    conn.commit()
    return conn


def get_current_price(symbol: str) -> float:
    """拉取最新收盘价，失败返回 0"""
    try:
        hist = yf.Ticker(symbol).history(period="2d", interval="1d", auto_adjust=True)
        return float(hist["Close"].dropna().iloc[-1])
    except Exception:
        return 0.0


# ── 开仓 ──────────────────────────────────────────────────────────

def open_position(
    long_sym: str, short_sym: str,
    direction: str,
    entry_price_long: float, entry_price_short: float,
    size_cny: float,
    stop_loss_pct: float = 0.02,
    take_profit_pct: float = 0.04,
    pair_name: str = "",
    note: str = "",
) -> str:
    """开仓，返回 trade_id"""
    trade_id = f"PT_{long_sym}_{short_sym}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:4]}"
    pname = pair_name or f"{long_sym}/{short_sym}"
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _get_conn()
    conn.execute("""
        INSERT INTO paper_trades
        (trade_id,date_open,pair_name,direction,long_sym,short_sym,
         entry_price_long,entry_price_short,size_cny,
         stop_loss_pct,take_profit_pct,note)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
        (trade_id, today, pname, direction,
         long_sym, short_sym,
         entry_price_long, entry_price_short, size_cny,
         stop_loss_pct, take_profit_pct, note)
    )
    conn.commit()
    conn.close()
    logger.info(f"[paper] 开仓 {trade_id} {pname} {direction}")
    return trade_id


# ── 平仓 ──────────────────────────────────────────────────────────

def close_position(trade_id: str, reason: str = "manual",
                   exit_long: float = 0.0, exit_short: float = 0.0) -> dict:
    """手动平仓，返回结算结果 dict"""
    conn = _get_conn()
    row = conn.execute(
        "SELECT * FROM paper_trades WHERE trade_id=? AND status='open'",
        (trade_id,)
    ).fetchone()
    if not row:
        conn.close()
        return {"ok": False, "msg": "仓位不存在或已平仓"}

    pos = dict(row)
    # 如果未传入价格则拉取
    ex_long  = exit_long  or get_current_price(pos["long_sym"])
    ex_short = exit_short or get_current_price(pos["short_sym"])

    if ex_long <= 0 or ex_short <= 0:
        conn.close()
        return {"ok": False, "msg": "无法获取当前价格"}

    long_ret  = (ex_long  - pos["entry_price_long"])  / pos["entry_price_long"]
    short_ret = (ex_short - pos["entry_price_short"]) / pos["entry_price_short"]

    direction = pos["direction"]
    is_long_a = "多" in direction or "LONG_A" in direction.upper()
    pnl_gross = long_ret - short_ret if is_long_a else short_ret - long_ret
    pnl_net   = round((pnl_gross - _COST_RT) * 100, 4)  # 转百分比

    today     = datetime.now().strftime("%Y-%m-%d")
    date_open = date.fromisoformat(pos["date_open"])
    hold_days = (date.today() - date_open).days

    conn.execute("""
        UPDATE paper_trades SET
            status='closed', date_close=?, exit_price_long=?, exit_price_short=?,
            pnl_pct=?, exit_reason=?, hold_days=?
        WHERE trade_id=?""",
        (today, ex_long, ex_short, pnl_net, reason, hold_days, trade_id)
    )
    conn.commit()
    conn.close()
    logger.info(f"[paper] 平仓 {trade_id} pnl={pnl_net:+.2f}% reason={reason}")
    return {"ok": True, "pnl_pct": pnl_net, "hold_days": hold_days, "exit_reason": reason}


# ── 实时浮动盈亏 ──────────────────────────────────────────────────

def calc_live_pnl(pos: dict, price_cache: dict = None) -> dict:
    """
    计算一个持仓的实时浮动盈亏。
    price_cache: {symbol: price} 可传入复用，避免重复拉取
    """
    if price_cache is None:
        price_cache = {}

    long_sym  = pos["long_sym"]
    short_sym = pos["short_sym"]
    px_long   = price_cache.get(long_sym)  or get_current_price(long_sym)
    px_short  = price_cache.get(short_sym) or get_current_price(short_sym)
    price_cache[long_sym]  = px_long
    price_cache[short_sym] = px_short

    if px_long <= 0 or px_short <= 0:
        return {**pos, "live_pnl_pct": None, "px_long": 0, "px_short": 0,
                "long_ret_pct": None, "short_ret_pct": None}

    long_ret  = (px_long  - pos["entry_price_long"])  / pos["entry_price_long"]
    short_ret = (px_short - pos["entry_price_short"]) / pos["entry_price_short"]
    direction = pos.get("direction", "")
    is_long_a = "多" in direction or "LONG_A" in direction.upper()
    pnl_gross = long_ret - short_ret if is_long_a else short_ret - long_ret
    pnl_net   = round((pnl_gross - _COST_RT) * 100, 4)

    return {
        **pos,
        "px_long":       round(px_long, 3),
        "px_short":      round(px_short, 3),
        "long_ret_pct":  round(long_ret * 100, 2),
        "short_ret_pct": round(short_ret * 100, 2),
        "live_pnl_pct":  pnl_net,
    }


def auto_check_positions() -> list[dict]:
    """
    检查所有持仓是否触达止盈/止损/超期，自动平仓。
    返回本次触发平仓的记录列表。
    """
    conn  = _get_conn()
    opens = [dict(r) for r in conn.execute(
        "SELECT * FROM paper_trades WHERE status='open'"
    ).fetchall()]
    conn.close()

    triggered = []
    price_cache = {}
    cfg = get_config()
    for pos in opens:
        live = calc_live_pnl(pos, price_cache)
        pnl  = live.get("live_pnl_pct")
        if pnl is None:
            continue
        date_open = date.fromisoformat(pos["date_open"])
        hold_days = (date.today() - date_open).days

        reason = None
        if pnl >= pos["take_profit_pct"] * 100:
            reason = "take_profit"
        elif pnl <= -pos["stop_loss_pct"] * 100:
            reason = "stop_loss"
        elif hold_days >= cfg.max_hold_days:
            reason = "max_hold"

        if reason:
            res = close_position(
                pos["trade_id"], reason=reason,
                exit_long=live["px_long"], exit_short=live["px_short"],
            )
            triggered.append({**pos, **res, "reason": reason})

    return triggered


# ── 查询 ──────────────────────────────────────────────────────────

def get_open_paper_positions() -> list[dict]:
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT * FROM paper_trades WHERE status='open' ORDER BY date_open DESC"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def get_closed_paper_trades(limit: int = 100) -> list[dict]:
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT * FROM paper_trades WHERE status='closed' ORDER BY date_close DESC LIMIT ?",
            (limit,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


# ── 绩效统计 ──────────────────────────────────────────────────────

def get_performance_stats() -> dict:
    trades = get_closed_paper_trades(limit=500)
    if not trades:
        return {"total_trades": 0}

    pnls = [t["pnl_pct"] for t in trades if t["pnl_pct"] is not None]
    if not pnls:
        return {"total_trades": len(trades)}

    wins     = [p for p in pnls if p > 0]
    losses   = [p for p in pnls if p <= 0]
    win_rate = len(wins) / len(pnls)
    avg_win  = sum(wins)  / len(wins)  if wins   else 0
    avg_loss = sum(losses) / len(losses) if losses else 0
    pf       = abs(avg_win * len(wins)) / max(abs(avg_loss * len(losses)), 1e-9)

    cumulative = 1.0
    nav_series = []
    for p in reversed(pnls):   # oldest first
        cumulative *= (1 + p / 100)
        nav_series.append(round(cumulative, 6))

    max_nav  = 1.0
    max_dd   = 0.0
    for v in nav_series:
        max_nav = max(max_nav, v)
        dd = (max_nav - v) / max_nav
        max_dd = max(max_dd, dd)

    reasons = {}
    for t in trades:
        r = t.get("exit_reason", "unknown") or "unknown"
        reasons[r] = reasons.get(r, 0) + 1

    hold_days_list = [t["hold_days"] for t in trades if t.get("hold_days")]

    return {
        "total_trades":   len(pnls),
        "win_rate":       round(win_rate, 4),
        "avg_pnl":        round(sum(pnls) / len(pnls), 4),
        "total_pnl":      round(sum(pnls), 4),
        "avg_win":        round(avg_win,  4),
        "avg_loss":       round(avg_loss, 4),
        "profit_factor":  round(pf, 3),
        "max_drawdown":   round(max_dd, 4),
        "nav_final":      round(cumulative, 4),
        "nav_series":     nav_series,
        "exit_reasons":   reasons,
        "avg_hold_days":  round(sum(hold_days_list) / len(hold_days_list), 1) if hold_days_list else 0,
    }
