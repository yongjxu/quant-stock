# -*- coding: utf-8 -*-
"""
学习模块：市场知识库 + 经验积累
- 内置 A 股市场规则、套利原理
- 从复盘模块写入新经验（Lessons Learned）
- 为 LLM 代理提供结构化背景知识（动态 system prompt 增强）
"""
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

from modules.hedge_system.config import DB_KNOWLEDGE, DATA_DIR
DB_FILE = DB_KNOWLEDGE   # 向后兼容

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# 内置市场知识（硬编码，不会被覆盖）
# ══════════════════════════════════════════════════════════════════

MARKET_RULES = """
【A股交易规则】
- 交易时间：09:30-11:30 / 13:00-15:00，周一至周五（节假日除外）
- T+1 制度：A股买入当日不可卖出，次日方可，B股T+0
- 涨跌停板：A股主板±10%，科创板/创业板±20%，ST股±5%
- 印花税：卖出0.1%（单边），佣金双边约0.03%
- 最小交易单位：100股/手
- B股：上海B股以美元计价，深圳B股以港币计价，成交量通常较小

【对冲套利核心原理】
- AB股配对：同一公司发行的A股与B股，基本面完全相同，存在长期价差均值回归特性
- 统计套利：当AB比价偏离历史均值超过1.2σ时，大概率向均值回归，方向相反做多/做空两腿
- 强弱对冲：个股相对指数（上证50ETF）短期超涨/超跌时，对冲大盘Beta获取Alpha
- 价差回归速度：通常在1~5个交易日内完成，持仓不宜超过3日
- 流动性要求：A腿日均成交额≥5000万，否则滑点过大无法有效执行

【风险认知】
- 对冲不等于无风险：高波动市场（VIX>25%年化）双腿可能同向运动
- B股流动性风险：成交极度萎缩时，止损无法按预期价格成交
- 系统性风险：市场崩溃时，所有相关性趋近1，对冲失效
- 小资金约束：5~20万每笔最多开2对，单腿最大1.5万，超过会影响市场
"""

STRATEGY_PRINCIPLES = """
【高胜率套利条件】
1. Z-score 在 1.2σ ~ 2.5σ 区间：太小收益不够覆盖成本，太大可能是结构性偏移
2. 近20日相关性 > 0.3（AB对）：相关性低说明两腿已分离，均值回归预期弱
3. 市场环境为 oscillating（震荡）或 low_vol：趋势市和高波动市假信号多
4. A腿成交额 ≥ 5000万：流动性充足，止损可靠
5. 盈亏比 ≥ 2:1：止盈2%~4%，止损1%~2%
6. 平仓后3日冷却：防止连续翻转被双向割韭菜
7. 周五不持仓过夜：周末消息面风险无法对冲

【有效信号特征（从历史中学到）】
- AB价差在历史75%分位数以上时，回归概率显著提升
- 信号出现后成交量放大（伴随偏离的资金是推动力，不是噪音）
- 两个相邻偏离信号同向出现（增强信号可靠性）
- 大盘情绪平稳（上证50日涨跌幅绝对值 < 1%）

【假信号特征（规避）】
- Z > 3.0：偏离过大，可能存在结构性变化（政策、分红、重组）
- 大盘单日跌幅 > 2%：系统性因素主导，套利失效
- B股成交额不足10万元：无法有效进出
- 信号出现在重要数据发布日（财报季、央行决议日）前后
"""


# ══════════════════════════════════════════════════════════════════
# 知识库数据库接口
# ══════════════════════════════════════════════════════════════════

def _get_conn() -> sqlite3.Connection:
    """knowledge.db — lessons + blacklist"""
    conn = sqlite3.connect(str(DB_KNOWLEDGE))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS lessons (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            date        TEXT NOT NULL,
            category    TEXT NOT NULL,   -- 'win'|'loss'|'threshold'|'pattern'
            title       TEXT NOT NULL,
            content     TEXT NOT NULL,
            impact      TEXT,            -- 影响了哪个参数
            confidence  REAL DEFAULT 0.7,
            active      INTEGER DEFAULT 1
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS blacklist (
            symbol  TEXT PRIMARY KEY,
            reason  TEXT,
            added   TEXT
        )
    """)
    conn.commit()
    return conn


def add_lesson(date: str, category: str, title: str, content: str,
               impact: str = "", confidence: float = 0.7):
    """写入一条新经验（由复盘模块调用）"""
    try:
        conn = _get_conn()
        conn.execute(
            "INSERT INTO lessons(date,category,title,content,impact,confidence) VALUES(?,?,?,?,?,?)",
            (date, category, title, content, impact, confidence)
        )
        conn.commit()
        conn.close()
        logger.info(f"[kb] 新经验已写入: [{category}] {title}")
    except Exception as e:
        logger.warning(f"[kb] add_lesson 失败: {e}")


def get_recent_lessons(n: int = 20, category: str = None) -> list[dict]:
    try:
        conn = _get_conn()
        if category:
            rows = conn.execute(
                "SELECT * FROM lessons WHERE active=1 AND category=? ORDER BY date DESC LIMIT ?",
                (category, n)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM lessons WHERE active=1 ORDER BY date DESC LIMIT ?",
                (n,)
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def add_blacklist(symbol: str, reason: str):
    try:
        conn = _get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO blacklist(symbol,reason,added) VALUES(?,?,?)",
            (symbol, reason, datetime.now().strftime("%Y-%m-%d"))
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[kb] blacklist 更新失败: {e}")


def get_blacklist() -> set[str]:
    try:
        conn = _get_conn()
        rows = conn.execute("SELECT symbol FROM blacklist").fetchall()
        conn.close()
        return {r["symbol"] for r in rows}
    except Exception:
        return set()


def build_agent_context(agent_name: str, extra: str = "") -> str:
    """
    为 LLM 代理构建动态 system prompt 增强文本：
    内置市场规则 + 策略原理 + 最近相关经验
    """
    lessons = get_recent_lessons(10)
    lesson_text = ""
    if lessons:
        lesson_text = "\n\n【历史复盘经验（最近{}条）】\n".format(len(lessons))
        for l in lessons:
            lesson_text += f"- [{l['category']}]{l['title']}: {l['content'][:120]}\n"

    return f"{MARKET_RULES}\n\n{STRATEGY_PRINCIPLES}{lesson_text}\n\n{extra}".strip()
