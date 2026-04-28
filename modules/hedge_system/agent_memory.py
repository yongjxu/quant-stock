# -*- coding: utf-8 -*-
"""
代理记忆模块：跟踪每个 LLM 代理的历史准确率
- 每笔交易关闭后记录每个代理的投票结果与实际盈亏
- 滚动计算各代理准确率（最近 20 笔）
- 动态调整投票权重（准确率高→权重高）
- 识别哪个代理系统性判断错误，供复盘分析
"""
import logging
import sqlite3
from collections import defaultdict
from datetime import datetime

import numpy as np

from modules.hedge_system.config import DB_AGENTS, get_config
DB_FILE = DB_AGENTS   # 向后兼容

logger = logging.getLogger(__name__)

AGENT_NAMES = ["技术面智能体", "资金面智能体", "市场环境智能体", "策略智能体", "风控智能体"]


def _get_conn():
    """agents.db — agent_votes + agent_diagnostics"""
    conn = sqlite3.connect(str(DB_AGENTS))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agent_votes (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id    TEXT NOT NULL,
            date        TEXT NOT NULL,
            agent_name  TEXT NOT NULL,
            vote        INTEGER,
            confidence  REAL,
            reason      TEXT,
            outcome     INTEGER,   -- 1=盈利 0=亏损 NULL=未平仓
            pnl_pct     REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agent_diagnostics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            date            TEXT NOT NULL,
            agent_name      TEXT NOT NULL,
            accuracy        REAL,
            n_trades        INTEGER,
            false_positive  INTEGER,
            false_negative  INTEGER,
            bias            TEXT,
            recommendation  TEXT
        )
    """)
    conn.commit()
    return conn


# ── 写入投票记录 ───────────────────────────────────────────────────

def record_votes(trade_id: str, date: str, agent_votes: list):
    """
    trade_id: 唯一标识，格式 "{pair_name}_{date}"
    agent_votes: list of AgentVote dataclass
    """
    try:
        conn = _get_conn()
        for av in agent_votes:
            conn.execute(
                """INSERT OR IGNORE INTO agent_votes
                   (trade_id,date,agent_name,vote,confidence,reason)
                   VALUES(?,?,?,?,?,?)""",
                (trade_id, date, av.agent, int(av.vote), av.confidence, av.reason)
            )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[mem] record_votes: {e}")


def update_outcomes(trade_id: str, pnl_pct: float):
    """交易平仓后回填结果"""
    outcome = 1 if pnl_pct > 0 else 0
    try:
        conn = _get_conn()
        conn.execute(
            "UPDATE agent_votes SET outcome=?, pnl_pct=? WHERE trade_id=?",
            (outcome, pnl_pct, trade_id)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[mem] update_outcomes: {e}")


# ── 统计准确率 ────────────────────────────────────────────────────

def get_agent_accuracy(window: int = 20) -> dict[str, float]:
    """
    返回每个代理最近 window 笔已结算投票的准确率。
    准确率 = "投票与结果一致" 的比率（vote==1 且盈利，或 vote==0 且亏损）
    冷启动：不足20笔时用贝叶斯平滑（先验0.60）
    """
    prior = 0.60
    smooth_n = 10
    result = {}

    try:
        conn = _get_conn()
        for agent in AGENT_NAMES:
            rows = conn.execute(
                """SELECT vote, outcome FROM agent_votes
                   WHERE agent_name=? AND outcome IS NOT NULL
                   ORDER BY date DESC LIMIT ?""",
                (agent, window)
            ).fetchall()
            if not rows:
                result[agent] = prior
                continue
            correct = sum(1 for r in rows if r["vote"] == r["outcome"])
            n       = len(rows)
            # 贝叶斯平滑
            acc = (correct + smooth_n * prior) / (n + smooth_n)
            result[agent] = round(acc, 4)
        conn.close()
    except Exception as e:
        logger.warning(f"[mem] get_agent_accuracy: {e}")
        result = {a: prior for a in AGENT_NAMES}
    return result


def get_weighted_threshold(agent_accuracy: dict[str, float]) -> float:
    """
    基于代理准确率计算加权投票阈值。
    总权重 = Σ accuracy_i × vote_i，通过条件：≥ 0.6 × sum(accuracies)
    """
    total = sum(agent_accuracy.values())
    return total * 0.60   # 通过条件：≥60%的加权票数


def should_allow_trade_weighted(agent_votes: list,
                                  agent_accuracy: dict[str, float]) -> tuple[bool, float]:
    """
    加权投票决策。
    Returns: (allow: bool, weighted_score: float in [0,1])
    """
    total_weight  = sum(agent_accuracy.get(av.agent, 0.60) for av in agent_votes)
    yes_weight    = sum(agent_accuracy.get(av.agent, 0.60) for av in agent_votes if av.vote)
    score         = yes_weight / max(total_weight, 1e-9)
    threshold     = get_config().min_yes_votes / len(agent_votes)   # 默认 4/5 = 0.80
    # 加权模式下用 0.72（稍宽松，避免因个别代理准确率低而过度拒绝）
    return score >= 0.72, round(score, 4)


# ── 代理诊断报告 ──────────────────────────────────────────────────

def diagnose_agents(window: int = 20) -> dict:
    """
    诊断各代理表现，识别系统性误判代理。
    返回: {agent: {accuracy, bias, worst_type, recommendation}}
    """
    try:
        conn = _get_conn()
        report = {}
        for agent in AGENT_NAMES:
            rows = conn.execute(
                """SELECT vote, outcome, pnl_pct FROM agent_votes
                   WHERE agent_name=? AND outcome IS NOT NULL
                   ORDER BY date DESC LIMIT ?""",
                (agent, window)
            ).fetchall()
            if len(rows) < 5:
                report[agent] = {"status": "数据不足", "accuracy": 0.60}
                continue

            n           = len(rows)
            correct     = sum(1 for r in rows if r["vote"] == r["outcome"])
            false_pos   = sum(1 for r in rows if r["vote"] == 1 and r["outcome"] == 0)  # 赞成但亏损
            false_neg   = sum(1 for r in rows if r["vote"] == 0 and r["outcome"] == 1)  # 反对但盈利
            acc         = correct / n

            # 偏向性
            if false_pos > false_neg * 1.5:
                bias = "过度乐观（过多假阳性）"
            elif false_neg > false_pos * 1.5:
                bias = "过度保守（过多假阴性）"
            else:
                bias = "均衡"

            recommendation = ""
            if acc < 0.50:
                recommendation = "严重不稳定，建议降低权重50%"
            elif acc < 0.55:
                recommendation = "略低于基准，建议观察5笔后再调整"
            else:
                recommendation = "表现正常"

            report[agent] = {
                "accuracy":       round(acc, 3),
                "n_trades":       n,
                "false_positive": false_pos,
                "false_negative": false_neg,
                "bias":           bias,
                "recommendation": recommendation,
            }
        conn.close()
        return report
    except Exception as e:
        logger.warning(f"[mem] diagnose_agents: {e}")
        return {}


def save_diagnostics_snapshot(diag: dict):
    """将 diagnose_agents() 的结果持久化到 agent_diagnostics 表"""
    if not diag:
        return
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        conn = _get_conn()
        for agent, info in diag.items():
            if not isinstance(info, dict) or "accuracy" not in info:
                continue
            conn.execute("""
                INSERT INTO agent_diagnostics
                (date,agent_name,accuracy,n_trades,false_positive,false_negative,bias,recommendation)
                VALUES(?,?,?,?,?,?,?,?)""",
                (today, agent,
                 info.get("accuracy", 0), info.get("n_trades", 0),
                 info.get("false_positive", 0), info.get("false_negative", 0),
                 info.get("bias", ""), info.get("recommendation", ""))
            )
        conn.commit()
        conn.close()
        logger.info(f"[mem] 代理诊断快照已保存 ({len(diag)} 个代理)")
    except Exception as e:
        logger.warning(f"[mem] save_diagnostics_snapshot: {e}")


def get_diagnostics_history(agent_name: str = None, n: int = 30) -> list[dict]:
    """查询代理诊断历史趋势"""
    try:
        conn = _get_conn()
        if agent_name:
            rows = conn.execute(
                "SELECT * FROM agent_diagnostics WHERE agent_name=? ORDER BY date DESC LIMIT ?",
                (agent_name, n)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM agent_diagnostics ORDER BY date DESC LIMIT ?",
                (n,)
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def get_weakest_agent(window: int = 20) -> str | None:
    """返回最近表现最差的代理名称"""
    acc = get_agent_accuracy(window)
    if not acc:
        return None
    return min(acc, key=acc.get)
