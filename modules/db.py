# -*- coding: utf-8 -*-
"""
PostgreSQL 数据库模块
连接配置、连接池管理、全部表的 CRUD 操作
存储内容：
  stock_prices       历史行情（OHLCV）
  stock_indicators   技术指标快照
  trade_signals      策略信号历史
  trade_log          交易日志（手动 + 自动）
  alerts             价格/信号预警记录
  ml_predictions     AI预测历史
  backtest_results   回测结果
  global_market      全球指数快照
  policy_watchlist   政策重点研究池
"""

import os
import json
import logging
import contextlib
from datetime import datetime
from typing import Optional

import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor, execute_values

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# 连接配置（优先读环境变量，回退到默认值）
# ══════════════════════════════════════════════════════════════════
DB_CONFIG = {
    "host":     os.getenv("POSTGRES_HOST",     "localhost"),
    "port":     int(os.getenv("POSTGRES_PORT", "5432")),
    "dbname":   os.getenv("POSTGRES_DB",       "quant_stock"),
    "user":     os.getenv("POSTGRES_USER",     "quant"),
    "password": os.getenv("POSTGRES_PASSWORD", "quant_dev_password"),
}

_pool: Optional[pool.ThreadedConnectionPool] = None


def get_pool() -> pool.ThreadedConnectionPool:
    """获取（或创建）全局连接池，minconn=2 maxconn=10"""
    global _pool
    if _pool is None or _pool.closed:
        _pool = pool.ThreadedConnectionPool(2, 10, **DB_CONFIG)
        logger.info("PostgreSQL 连接池已创建")
    return _pool


@contextlib.contextmanager
def get_conn():
    """上下文管理器：自动获取/归还连接，异常自动回滚"""
    conn = get_pool().getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        get_pool().putconn(conn)


def ping() -> bool:
    """测试数据库连通性"""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True
    except Exception as e:
        logger.warning(f"DB ping 失败: {e}")
        return False


# ══════════════════════════════════════════════════════════════════
# Schema 初始化（幂等，安全重复执行）
# ══════════════════════════════════════════════════════════════════

DDL = """
-- 历史行情
CREATE TABLE IF NOT EXISTS stock_prices (
    id            BIGSERIAL PRIMARY KEY,
    symbol        VARCHAR(20)    NOT NULL,
    trade_date    TIMESTAMPTZ    NOT NULL,
    interval_type VARCHAR(10)    NOT NULL DEFAULT '1d',
    open          NUMERIC(14,4),
    high          NUMERIC(14,4),
    low           NUMERIC(14,4),
    close         NUMERIC(14,4),
    volume        BIGINT,
    amount        NUMERIC(22,4),
    created_at    TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    UNIQUE (symbol, trade_date, interval_type)
);
CREATE INDEX IF NOT EXISTS idx_sp_symbol_date ON stock_prices(symbol, trade_date DESC);

-- 技术指标快照（每次刷新写入最新一行）
CREATE TABLE IF NOT EXISTS stock_indicators (
    id            BIGSERIAL PRIMARY KEY,
    symbol        VARCHAR(20)    NOT NULL,
    trade_date    TIMESTAMPTZ    NOT NULL,
    interval_type VARCHAR(10)    NOT NULL DEFAULT '1d',
    ma5           NUMERIC(14,4),
    ma20          NUMERIC(14,4),
    ma60          NUMERIC(14,4),
    ma120         NUMERIC(14,4),
    ema12         NUMERIC(14,4),
    ema26         NUMERIC(14,4),
    macd          NUMERIC(14,6),
    macd_signal   NUMERIC(14,6),
    macd_hist     NUMERIC(14,6),
    boll_upper    NUMERIC(14,4),
    boll_mid      NUMERIC(14,4),
    boll_lower    NUMERIC(14,4),
    kdj_k         NUMERIC(10,4),
    kdj_d         NUMERIC(10,4),
    kdj_j         NUMERIC(10,4),
    rsi6          NUMERIC(10,4),
    rsi14         NUMERIC(10,4),
    cci           NUMERIC(12,4),
    obv           NUMERIC(22,4),
    vol_ratio     NUMERIC(10,4),
    created_at    TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    UNIQUE (symbol, trade_date, interval_type)
);
CREATE INDEX IF NOT EXISTS idx_si_symbol_date ON stock_indicators(symbol, trade_date DESC);

-- 策略信号历史
CREATE TABLE IF NOT EXISTS trade_signals (
    id             BIGSERIAL PRIMARY KEY,
    symbol         VARCHAR(20)    NOT NULL,
    signal_date    TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    signal_type    VARCHAR(20)    NOT NULL,
    market_type    VARCHAR(30),
    strategy       VARCHAR(120),
    confidence     VARCHAR(5),
    score          SMALLINT,
    price          NUMERIC(14,4),
    reason         TEXT,
    stop_loss      NUMERIC(14,4),
    take_profit    NUMERIC(14,4),
    position_pct   SMALLINT,
    position_label VARCHAR(20),
    created_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_ts_symbol_date ON trade_signals(symbol, signal_date DESC);

-- 交易日志（手动 + 自动）
CREATE TABLE IF NOT EXISTS trade_log (
    id           BIGSERIAL PRIMARY KEY,
    symbol       VARCHAR(20)    NOT NULL,
    name         VARCHAR(60),
    signal_text  VARCHAR(20),
    market_type  VARCHAR(30),
    price        NUMERIC(14,4),
    score        SMALLINT,
    reason       TEXT,
    strategy     VARCHAR(120),
    source       VARCHAR(20)    DEFAULT 'auto',
    ts           TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_tl_symbol ON trade_log(symbol, ts DESC);

-- 价格/信号预警记录
CREATE TABLE IF NOT EXISTS alerts (
    id        BIGSERIAL PRIMARY KEY,
    symbol    VARCHAR(20),
    message   TEXT,
    price     NUMERIC(14,4),
    ts        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- AI 预测历史
CREATE TABLE IF NOT EXISTS ml_predictions (
    id             BIGSERIAL PRIMARY KEY,
    symbol         VARCHAR(20)    NOT NULL,
    pred_date      TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    pred_3d        VARCHAR(10),
    pred_5d        VARCHAR(10),
    prob_up_3d     NUMERIC(6,2),
    prob_side_3d   NUMERIC(6,2),
    prob_down_3d   NUMERIC(6,2),
    prob_up_5d     NUMERIC(6,2),
    prob_side_5d   NUMERIC(6,2),
    prob_down_5d   NUMERIC(6,2),
    conf_3d        VARCHAR(5),
    conf_5d        VARCHAR(5),
    acc_1m         NUMERIC(6,2),
    acc_3m         NUMERIC(6,2),
    created_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_mp_symbol_date ON ml_predictions(symbol, pred_date DESC);

-- 回测结果
CREATE TABLE IF NOT EXISTS backtest_results (
    id               BIGSERIAL PRIMARY KEY,
    symbol           VARCHAR(20)    NOT NULL,
    start_date       DATE,
    end_date         DATE,
    interval_type    VARCHAR(10)    DEFAULT '1d',
    total_trades     INTEGER,
    win_rate         NUMERIC(6,2),
    total_return     NUMERIC(10,4),
    max_drawdown     NUMERIC(10,4),
    sharpe_ratio     NUMERIC(10,4),
    profit_factor    NUMERIC(10,4),
    buy_hold_return  NUMERIC(10,4),
    params           JSONB,
    trades_json      JSONB,
    created_at       TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);

-- 全球指数快照
CREATE TABLE IF NOT EXISTS global_market (
    id           BIGSERIAL PRIMARY KEY,
    index_name   VARCHAR(50)    NOT NULL,
    symbol       VARCHAR(20),
    price        NUMERIC(14,4),
    change_pct   NUMERIC(8,4),
    volume       BIGINT,
    trade_date   TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    created_at   TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_gm_date ON global_market(trade_date DESC);

-- 政策重点研究池
CREATE TABLE IF NOT EXISTS policy_watchlist (
    id           BIGSERIAL PRIMARY KEY,
    symbol       VARCHAR(20)    NOT NULL UNIQUE,
    name         VARCHAR(60),
    policy_title VARCHAR(250),
    direction    VARCHAR(10),
    intensity    SMALLINT,
    logic        TEXT,
    category     VARCHAR(30),
    added_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);
"""


def init_schema():
    """执行建表 DDL（幂等，可重复调用）"""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(DDL)
        logger.info("数据库 Schema 初始化完成")
        return True
    except Exception as e:
        logger.error(f"Schema 初始化失败: {e}")
        return False


# ══════════════════════════════════════════════════════════════════
# stock_prices — 历史行情
# ══════════════════════════════════════════════════════════════════

def upsert_stock_prices(symbol: str, df, interval_type: str = "1d"):
    """
    批量写入 OHLCV，已存在则更新。
    df: 含 open/high/low/close/volume 列的 DataFrame（index 为 DatetimeIndex）
    """
    if df is None or df.empty:
        return 0

    rows = []
    for ts, row in df.iterrows():
        rows.append((
            symbol,
            ts,
            interval_type,
            _f(row, "open"),
            _f(row, "high"),
            _f(row, "low"),
            _f(row, "close"),
            _i(row, "volume"),
            _f(row, "amount"),
        ))

    sql = """
        INSERT INTO stock_prices
            (symbol, trade_date, interval_type, open, high, low, close, volume, amount)
        VALUES %s
        ON CONFLICT (symbol, trade_date, interval_type) DO UPDATE SET
            open   = EXCLUDED.open,
            high   = EXCLUDED.high,
            low    = EXCLUDED.low,
            close  = EXCLUDED.close,
            volume = EXCLUDED.volume,
            amount = EXCLUDED.amount
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                execute_values(cur, sql, rows)
        return len(rows)
    except Exception as e:
        logger.error(f"upsert_stock_prices [{symbol}] 失败: {e}")
        return 0


def query_stock_prices(symbol: str, interval_type: str = "1d",
                       limit: int = 300) -> list:
    """查询历史行情，按日期降序返回 list[dict]"""
    sql = """
        SELECT symbol, trade_date, open, high, low, close, volume, amount
        FROM   stock_prices
        WHERE  symbol = %s AND interval_type = %s
        ORDER  BY trade_date DESC
        LIMIT  %s
    """
    return _fetchall(sql, (symbol, interval_type, limit))


# ══════════════════════════════════════════════════════════════════
# stock_indicators — 技术指标
# ══════════════════════════════════════════════════════════════════

def upsert_latest_indicators(symbol: str, df, interval_type: str = "1d"):
    """写入最近 N 日指标快照（默认写最新60条，避免表过大）"""
    if df is None or df.empty:
        return 0

    indicator_cols = [
        "ma5","ma20","ma60","ma120","ema12","ema26",
        "macd","macd_signal","macd_hist",
        "boll_upper","boll_mid","boll_lower",
        "kdj_k","kdj_d","kdj_j",
        "rsi6","rsi14","cci","obv","vol_ratio",
    ]
    rows = []
    for ts, row in df.tail(60).iterrows():
        r = [symbol, ts, interval_type]
        r += [_f(row, c) for c in indicator_cols]
        rows.append(tuple(r))

    cols = ", ".join(indicator_cols)
    placeholders = ", ".join(["%s"] * len(indicator_cols))
    updates = ", ".join([f"{c} = EXCLUDED.{c}" for c in indicator_cols])

    sql = f"""
        INSERT INTO stock_indicators
            (symbol, trade_date, interval_type, {cols})
        VALUES %s
        ON CONFLICT (symbol, trade_date, interval_type) DO UPDATE SET
            {updates}
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                execute_values(cur, sql, rows)
        return len(rows)
    except Exception as e:
        logger.error(f"upsert_latest_indicators [{symbol}] 失败: {e}")
        return 0


def query_latest_indicators(symbol: str, interval_type: str = "1d",
                             limit: int = 10) -> list:
    sql = """
        SELECT * FROM stock_indicators
        WHERE  symbol = %s AND interval_type = %s
        ORDER  BY trade_date DESC
        LIMIT  %s
    """
    return _fetchall(sql, (symbol, interval_type, limit))


# ══════════════════════════════════════════════════════════════════
# trade_signals — 策略信号历史
# ══════════════════════════════════════════════════════════════════

def insert_trade_signal(symbol: str, signal: dict, market_type: str,
                         score: int, price: float,
                         stop: dict = None, position: dict = None):
    """写入一条策略信号记录"""
    sql = """
        INSERT INTO trade_signals
            (symbol, signal_type, market_type, strategy, confidence,
             score, price, reason, stop_loss, take_profit,
             position_pct, position_label)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    symbol,
                    signal.get("signal", "WATCH"),
                    market_type,
                    signal.get("strategy", ""),
                    signal.get("confidence", ""),
                    score,
                    price,
                    signal.get("reason", "")[:500],
                    stop.get("stop_loss")    if stop     else None,
                    stop.get("take_profit")  if stop     else None,
                    position.get("position_pct") if position else None,
                    position.get("position")     if position else None,
                ))
    except Exception as e:
        logger.error(f"insert_trade_signal [{symbol}] 失败: {e}")


def query_trade_signals(symbol: str = None, limit: int = 100) -> list:
    if symbol:
        sql  = "SELECT * FROM trade_signals WHERE symbol=%s ORDER BY signal_date DESC LIMIT %s"
        args = (symbol, limit)
    else:
        sql  = "SELECT * FROM trade_signals ORDER BY signal_date DESC LIMIT %s"
        args = (limit,)
    return _fetchall(sql, args)


# ══════════════════════════════════════════════════════════════════
# trade_log — 交易日志
# ══════════════════════════════════════════════════════════════════

def insert_trade_log(entry: dict):
    sql = """
        INSERT INTO trade_log
            (symbol, name, signal_text, market_type, price,
             score, reason, strategy, source)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    entry.get("symbol", ""),
                    entry.get("name", "")[:60],
                    entry.get("signal_text", ""),
                    entry.get("market_type", ""),
                    entry.get("price"),
                    entry.get("score"),
                    str(entry.get("reason", ""))[:500],
                    entry.get("strategy", ""),
                    entry.get("source", "auto"),
                ))
    except Exception as e:
        logger.error(f"insert_trade_log 失败: {e}")


def query_trade_log(symbol: str = None, limit: int = 200) -> list:
    if symbol:
        sql  = "SELECT * FROM trade_log WHERE symbol=%s ORDER BY ts DESC LIMIT %s"
        args = (symbol, limit)
    else:
        sql  = "SELECT * FROM trade_log ORDER BY ts DESC LIMIT %s"
        args = (limit,)
    return _fetchall(sql, args)


# ══════════════════════════════════════════════════════════════════
# alerts — 预警记录
# ══════════════════════════════════════════════════════════════════

def insert_alert(symbol: str, message: str, price: float = None):
    sql = "INSERT INTO alerts (symbol, message, price) VALUES (%s,%s,%s)"
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (symbol, message[:500], price))
    except Exception as e:
        logger.error(f"insert_alert 失败: {e}")


def query_alerts(limit: int = 50) -> list:
    return _fetchall(
        "SELECT * FROM alerts ORDER BY ts DESC LIMIT %s", (limit,)
    )


# ══════════════════════════════════════════════════════════════════
# ml_predictions — AI 预测历史
# ══════════════════════════════════════════════════════════════════

def insert_ml_prediction(symbol: str, ml_result: dict):
    """写入 ML 预测结果"""
    p3 = ml_result.get("3d", {})
    p5 = ml_result.get("5d", {})
    pr3 = p3.get("probabilities", {})
    pr5 = p5.get("probabilities", {})

    sql = """
        INSERT INTO ml_predictions
            (symbol, pred_3d, pred_5d,
             prob_up_3d, prob_side_3d, prob_down_3d,
             prob_up_5d, prob_side_5d, prob_down_5d,
             conf_3d, conf_5d, acc_1m, acc_3m)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    symbol,
                    p3.get("prediction"),
                    p5.get("prediction"),
                    pr3.get("上涨"), pr3.get("震荡"), pr3.get("下跌"),
                    pr5.get("上涨"), pr5.get("震荡"), pr5.get("下跌"),
                    p3.get("confidence"),
                    p5.get("confidence"),
                    ml_result.get("acc_1m"),
                    ml_result.get("acc_3m"),
                ))
    except Exception as e:
        logger.error(f"insert_ml_prediction [{symbol}] 失败: {e}")


def query_ml_predictions(symbol: str, limit: int = 30) -> list:
    return _fetchall(
        "SELECT * FROM ml_predictions WHERE symbol=%s ORDER BY pred_date DESC LIMIT %s",
        (symbol, limit)
    )


# ══════════════════════════════════════════════════════════════════
# backtest_results — 回测结果
# ══════════════════════════════════════════════════════════════════

def insert_backtest_result(symbol: str, result: dict, params: dict,
                            interval_type: str = "1d"):
    """保存一次回测结果"""
    m = result.get("metrics", {})
    sql = """
        INSERT INTO backtest_results
            (symbol, start_date, end_date, interval_type,
             total_trades, win_rate, total_return, max_drawdown,
             sharpe_ratio, profit_factor, buy_hold_return,
             params, trades_json)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    symbol,
                    result.get("start_date"),
                    result.get("end_date"),
                    interval_type,
                    m.get("total_trades"),
                    m.get("win_rate"),
                    m.get("total_return"),
                    m.get("max_drawdown"),
                    m.get("sharpe_ratio"),
                    m.get("profit_factor"),
                    result.get("buy_hold_return"),
                    json.dumps(params, default=str),
                    json.dumps(result.get("trades", []), default=str),
                ))
    except Exception as e:
        logger.error(f"insert_backtest_result [{symbol}] 失败: {e}")


def query_backtest_results(symbol: str = None, limit: int = 20) -> list:
    if symbol:
        sql  = "SELECT * FROM backtest_results WHERE symbol=%s ORDER BY created_at DESC LIMIT %s"
        args = (symbol, limit)
    else:
        sql  = "SELECT * FROM backtest_results ORDER BY created_at DESC LIMIT %s"
        args = (limit,)
    return _fetchall(sql, args)


# ══════════════════════════════════════════════════════════════════
# global_market — 全球指数快照
# ══════════════════════════════════════════════════════════════════

def upsert_global_market(global_data: dict):
    """批量写入全球指数当日快照"""
    rows = []
    for name, d in global_data.items():
        if d.get("price") is None:
            continue
        rows.append((
            name,
            d.get("symbol", ""),
            d.get("price"),
            d.get("change_pct"),
            int(d.get("volume") or 0),
        ))
    if not rows:
        return

    sql = """
        INSERT INTO global_market (index_name, symbol, price, change_pct, volume)
        VALUES %s
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                execute_values(cur, sql, rows)
    except Exception as e:
        logger.error(f"upsert_global_market 失败: {e}")


def query_global_market(limit: int = 14) -> list:
    """查询最近 N 条全球指数快照（按时间降序）"""
    return _fetchall(
        "SELECT * FROM global_market ORDER BY trade_date DESC LIMIT %s",
        (limit,)
    )


# ══════════════════════════════════════════════════════════════════
# policy_watchlist — 政策重点研究池
# ══════════════════════════════════════════════════════════════════

def sync_policy_watchlist(policy_stocks: list):
    """
    将政策分析模块的股票列表同步到数据库（upsert by symbol）
    policy_stocks: get_all_policy_stocks() 的返回值
    """
    if not policy_stocks:
        return

    rows = [
        (
            s["symbol"], s["name"], s["policy_title"],
            s["direction"], s["intensity"], s["logic"], s["category"],
        )
        for s in policy_stocks
    ]
    sql = """
        INSERT INTO policy_watchlist
            (symbol, name, policy_title, direction, intensity, logic, category)
        VALUES %s
        ON CONFLICT (symbol) DO UPDATE SET
            name         = EXCLUDED.name,
            policy_title = EXCLUDED.policy_title,
            direction    = EXCLUDED.direction,
            intensity    = EXCLUDED.intensity,
            logic        = EXCLUDED.logic,
            category     = EXCLUDED.category
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                execute_values(cur, sql, rows)
        logger.info(f"policy_watchlist 同步 {len(rows)} 条")
    except Exception as e:
        logger.error(f"sync_policy_watchlist 失败: {e}")


def query_policy_watchlist(direction: str = None) -> list:
    if direction:
        return _fetchall(
            "SELECT * FROM policy_watchlist WHERE direction=%s ORDER BY intensity DESC",
            (direction,)
        )
    return _fetchall(
        "SELECT * FROM policy_watchlist ORDER BY intensity DESC, added_at DESC",
        ()
    )


# ══════════════════════════════════════════════════════════════════
# 统计/概览查询
# ══════════════════════════════════════════════════════════════════

def get_db_stats() -> dict:
    """返回各表行数，用于界面展示"""
    tables = [
        "stock_prices", "stock_indicators", "trade_signals",
        "trade_log", "alerts", "ml_predictions",
        "backtest_results", "global_market", "policy_watchlist",
    ]
    stats = {}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                for t in tables:
                    cur.execute(f"SELECT COUNT(*) FROM {t}")
                    stats[t] = cur.fetchone()[0]
    except Exception as e:
        logger.error(f"get_db_stats 失败: {e}")
    return stats


def get_signal_summary(days: int = 7) -> list:
    """最近 N 天的信号汇总（按信号类型统计）"""
    sql = """
        SELECT signal_type, COUNT(*) AS cnt,
               ROUND(AVG(score),1) AS avg_score
        FROM   trade_signals
        WHERE  signal_date >= NOW() - INTERVAL '%s days'
        GROUP  BY signal_type
        ORDER  BY cnt DESC
    """
    return _fetchall(sql, (days,))


def get_recent_strong_signals(min_score: int = 7, limit: int = 20) -> list:
    """查询高强度信号（供总览页快速展示）"""
    sql = """
        SELECT DISTINCT ON (symbol)
               symbol, signal_type, market_type, strategy,
               confidence, score, price, reason, signal_date
        FROM   trade_signals
        WHERE  score >= %s
          AND  signal_type IN ('BUY','SELL','STOP_LOSS')
        ORDER  BY symbol, signal_date DESC
        LIMIT  %s
    """
    return _fetchall(sql, (min_score, limit))


# ══════════════════════════════════════════════════════════════════
# 内部辅助
# ══════════════════════════════════════════════════════════════════

def _fetchall(sql: str, args: tuple) -> list:
    try:
        with get_conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, args)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        logger.error(f"查询失败: {e}\nSQL: {sql[:120]}")
        return []


def _f(row, col: str):
    """安全提取浮点值"""
    import math
    try:
        v = row[col]
        return None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)
    except Exception:
        return None


def _i(row, col: str):
    """安全提取整数值"""
    try:
        v = row[col]
        return None if v is None else int(v)
    except Exception:
        return None
