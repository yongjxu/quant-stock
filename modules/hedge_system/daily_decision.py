# -*- coding: utf-8 -*-
"""
决策模块：每日盘前执行，输出 decision_today.json
流程：
  Qlib 扫描候选信号
  → ML 预过滤（信号质量分）
  → LLM 5智能体投票（带记忆权重 + 知识库上下文）
  → 风控 + 仓位计算
  → 输出 JSON 决策单 + 记录到数据库
"""
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from modules.hedge_system.config import DB_TRADES, DB_SYSTEM, DECISION_FILE, get_config
DB_FILE = DB_TRADES   # 向后兼容
from modules.hedge_system.knowledge_base import build_agent_context, get_blacklist
from modules.hedge_system.feature_engineer import (
    signal_to_features, predict_signal_quality, model_info
)
from modules.hedge_system.agent_memory import (
    get_agent_accuracy, should_allow_trade_weighted,
    record_votes, AGENT_NAMES
)
from modules.qlib_signals  import SignalGenerator, QlibDataProvider, AB_PAIRS, SSE50_ETF
from modules.llm_agents    import run_voting, PROVIDER_ANTHROPIC
from modules.qlib_hedge_engine import (
    RiskController, PositionSizer, _rolling_win_rate,
    _adaptive_stop, _half_kelly
)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# 持仓数据库
# ══════════════════════════════════════════════════════════════════

def _get_conn():
    """trades.db — open_positions + closed_trades"""
    conn = sqlite3.connect(str(DB_TRADES))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS open_positions (
            trade_id          TEXT PRIMARY KEY,
            date_open         TEXT,
            pair_name         TEXT,
            signal_type       TEXT,
            direction         TEXT,
            long_sym          TEXT,
            short_sym         TEXT,
            entry_price_long  REAL,
            entry_price_short REAL,
            size_long_cny     REAL,
            size_short_cny    REAL,
            stop_loss_pct     REAL,
            take_profit_pct   REAL,
            entry_zscore      REAL,
            ml_score          REAL,
            yes_votes         INTEGER,
            features_json     TEXT,
            status            TEXT DEFAULT 'open'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS closed_trades (
            trade_id          TEXT PRIMARY KEY,
            date_open         TEXT,
            date_close        TEXT,
            pair_name         TEXT,
            signal_type       TEXT,
            direction         TEXT,
            long_sym          TEXT,
            short_sym         TEXT,
            pnl_pct           REAL,
            pnl_gross         REAL,
            exit_price_long   REAL,
            exit_price_short  REAL,
            exit_reason       TEXT,
            hold_days         INTEGER,
            entry_zscore      REAL,
            ml_score          REAL,
            yes_votes         INTEGER,
            features_json     TEXT
        )
    """)
    conn.commit()
    return conn


def _get_system_conn():
    """system.db — evolution_log"""
    conn = sqlite3.connect(str(DB_SYSTEM))
    conn.row_factory = sqlite3.Row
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


def save_open_position(trade_id: str, decision: dict):
    try:
        conn = _get_conn()
        conn.execute("""
            INSERT OR REPLACE INTO open_positions
            (trade_id,date_open,pair_name,signal_type,direction,
             long_sym,short_sym,entry_price_long,entry_price_short,
             size_long_cny,size_short_cny,stop_loss_pct,take_profit_pct,
             entry_zscore,ml_score,yes_votes,features_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (trade_id, decision["date"], decision["strategy_pair"],
             decision.get("signal_type","ab_spread"), decision["direction_long"],
             decision["direction_long"], decision["direction_short"],
             decision["entry_price"].get("long",0),
             decision["entry_price"].get("short",0),
             decision["position_size"], decision["position_size"],
             float(decision["stop_loss"].strip("%")) / 100,
             float(decision["take_profit"].strip("%")) / 100,
             decision.get("entry_zscore",0),
             decision.get("ml_score",0),
             decision.get("agent_votes",{}).get("yes_count",0),
             json.dumps(decision.get("features",{}), ensure_ascii=False))
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[dd] save_open_position: {e}")


def get_open_positions() -> list[dict]:
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT * FROM open_positions WHERE status='open'"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════
# 核心决策流水线
# ══════════════════════════════════════════════════════════════════

class DailyDecisionEngine:
    """
    每日决策引擎，整合学习/训练/决策三模块。
    调用方式：
        engine = DailyDecisionEngine(capital=100000, api_key="...", provider="anthropic")
        decisions = engine.run()
    """

    def __init__(self, capital: float = None, api_key: str = "",
                 provider: str = PROVIDER_ANTHROPIC,
                 symbols: list[str] = None, name_map: dict = None):
        self.cfg      = get_config()
        self.capital  = capital or self.cfg.capital
        self.api_key  = api_key
        self.provider = provider
        self.symbols  = symbols or []
        self.name_map = name_map or {}

        self.data_prov = QlibDataProvider()
        self.gen       = SignalGenerator(self.data_prov)
        self.risk      = RiskController(
            max_pairs=self.cfg.max_pairs,
            max_consec_losses=2
        )
        self.sizer = PositionSizer(
            capital=self.capital,
            max_risk_pct=self.cfg.max_risk_pct,
            max_leg_pct=self.cfg.max_leg_pct,
        )
        # 加载代理准确率
        self.agent_acc = get_agent_accuracy(window=self.cfg.evolve_window)
        # 黑名单
        self.blacklist = get_blacklist()

    def run(self) -> list[dict]:
        """主入口：执行完整决策流水线，返回决策列表"""
        today = datetime.now().strftime("%Y-%m-%d")
        logger.info(f"[dd] === 开始 {today} 决策 === {self.cfg.summary()}")

        self.risk.reset_daily()
        decisions = []

        # ── Step 1: 扫描候选信号 ──────────────────────────────────
        logger.info("[dd] Step1: Qlib 扫描信号…")
        ab_signals  = self.gen.scan_ab_signals(
            period="1y", entry_z=self.cfg.ab_z_entry
        )
        str_signals = self.gen.scan_strength_signals(
            self.symbols, self.name_map,
            period="1y", entry_z=1.5
        )
        candidates = ab_signals + str_signals
        logger.info(f"[dd] 候选信号：AB={len(ab_signals)} 强弱={len(str_signals)}")

        # ── Step 2: 黑名单 + 流动性门槛过滤 ──────────────────────
        min_tv = getattr(self.cfg, "min_turnover_m", 500)
        before = len(candidates)
        candidates = [s for s in candidates
                      if s.long_sym  not in self.blacklist
                      and s.short_sym not in self.blacklist
                      and s.avg_turnover_m >= min_tv]
        if len(candidates) < before:
            logger.info(f"[dd] 流动性门槛过滤：{before}→{len(candidates)} "
                        f"（min_turnover={min_tv:.0f}M）")

        # ── Step 3: ML 预过滤 ────────────────────────────────────
        ml_info = model_info()
        logger.info(f"[dd] ML模型状态: {'已训练' if ml_info['trained'] else '未训练（跳过预过滤）'}")
        filtered = []
        for sig in candidates:
            feat  = signal_to_features(
                sig, sig.market_regime,
                recent_wr=self._get_pair_win_rate(sig.pair_name),
                agent_acc=sum(self.agent_acc.values()) / max(len(self.agent_acc), 1),
            )
            score = predict_signal_quality(feat)
            feat["ml_score"] = round(float(score), 4)   # 写入 features_json，供回放和分析用
            if score >= self.cfg.ml_min_score:
                filtered.append((sig, feat, score))
                logger.debug(f"[dd] {sig.pair_name} ML分={score:.3f} ✅通过")
            else:
                logger.debug(f"[dd] {sig.pair_name} ML分={score:.3f} ❌拦截")

        # 按 ML 分 + Z绝对值 综合排序
        filtered.sort(key=lambda x: (x[2] + abs(x[0].zscore) * 0.1), reverse=True)
        logger.info(f"[dd] ML过滤后：{len(filtered)}/{len(candidates)} 个信号进入投票")

        # ── Step 4: LLM 5代理投票 ────────────────────────────────
        for sig, feat, ml_score in filtered[:6]:
            ok, reason = self.risk.can_open(sig)
            if not ok:
                logger.info(f"[dd] {sig.pair_name} 风控拒绝: {reason}")
                continue

            # 构建带知识库增强的上下文
            kb_context = build_agent_context(
                "", extra=f"当前信号: {sig.pair_name} Z={sig.zscore:.2f} ML质量分={ml_score:.2f}"
            )
            voting = run_voting(
                sig, self.api_key,
                extra_context={"knowledge_base": kb_context[:500]},
                provider=self.provider,
            )

            # 记录投票到代理记忆
            trade_id = f"{sig.pair_name}_{today}"
            record_votes(trade_id, today, voting.agent_votes)

            # 加权投票判断
            if self.cfg.use_weighted_vote:
                allow, w_score = should_allow_trade_weighted(voting.agent_votes, self.agent_acc)
            else:
                allow  = voting.allow_trade
                w_score = voting.yes_votes / 5

            if not allow:
                logger.info(f"[dd] {sig.pair_name} 投票未通过: {voting.yes_votes}/5 加权={w_score:.2f}")
                decisions.append(self._build_reject_decision(today, sig, voting, ml_score, w_score))
                continue

            # ── Step 5: 仓位计算 ─────────────────────────────────
            sz    = self.sizer.calc(sig, voting, self._get_pair_win_rate(sig.pair_name))
            d     = self._build_decision(today, sig, voting, sz, feat, ml_score, w_score)
            decisions.append(d)

            # 注册到风控
            logger.info(f"[dd] ✅ {sig.pair_name} 开仓决策：{sig.direction} Z={sig.zscore:.2f} 仓位¥{sz['size_long_cny']:,.0f}")

        # ── Step 6: 写 JSON 文件 ────────────────────────────────
        self._write_decision_file(today, decisions)
        return decisions

    # ── 辅助方法 ──────────────────────────────────────────────────

    def _get_pair_win_rate(self, pair_name: str) -> float:
        try:
            conn = _get_conn()
            rows = conn.execute(
                """SELECT pnl_pct FROM closed_trades
                   WHERE pair_name=? ORDER BY date_close DESC LIMIT 20""",
                (pair_name,)
            ).fetchall()
            conn.close()
            if not rows:
                return 0.55
            wins = sum(1 for r in rows if r["pnl_pct"] > 0)
            return (wins + 5 * 0.55) / (len(rows) + 5)
        except Exception:
            return 0.55

    def _build_decision(self, today: str, sig, voting, sz: dict,
                         feat: dict, ml_score: float, w_score: float) -> dict:
        cfg   = self.cfg
        stop  = round(voting.final_stop_pct * 100, 2)
        tp    = round(sig.take_profit_pct * 100, 2)
        conf  = int(w_score * 100)

        d = {
            "date":           today,
            "strategy_pair":  f"{sig.long_sym} / {sig.short_sym}",
            "signal_type":    sig.signal_type,
            "pair_name":      sig.pair_name,
            "direction_long":  sig.long_sym,
            "direction_short": sig.short_sym,
            "direction":       sig.direction,
            "position_size":   int(sz["size_long_cny"]),
            "lots_long":       sz["lots_long"],
            "lots_short":      sz["lots_short"],
            "entry_price": {
                "long":  sig.trigger_price_long,
                "short": sig.trigger_price_short,
            },
            "entry_zscore":   round(sig.zscore, 3),
            "take_profit":    f"{tp}%",
            "stop_loss":      f"-{stop}%",
            "hold_days":      cfg.max_hold_days,
            "market_regime":  sig.market_regime,
            "ml_score":       ml_score,
            "confidence":     conf,
            "agent_votes": {
                "yes_count":   voting.yes_votes,
                "no_count":    voting.no_votes,
                "weighted_score": round(w_score, 3),
                "detail": [
                    {"agent": av.agent, "vote": av.vote,
                     "confidence": av.confidence, "reason": av.reason}
                    for av in voting.agent_votes
                ],
            },
            "risk_metrics": {
                "stop_loss_pct":   voting.final_stop_pct,
                "take_profit_pct": sig.take_profit_pct,
                "rr_ratio":        round(sig.take_profit_pct / max(voting.final_stop_pct, 0.001), 2),
                "kelly_pct":       sz.get("kelly_frac", 0),
                "est_cost_pct":    cfg.cost_rt,
                "max_risk_cny":    round(sz["size_long_cny"] * voting.final_stop_pct, 0),
            },
            "reason": voting.summary.split("\n")[0],
            "features": feat,
            "action": "OPEN",
        }
        save_open_position(f"{sig.pair_name}_{today}", d)
        return d

    def _build_reject_decision(self, today: str, sig, voting,
                                 ml_score: float, w_score: float) -> dict:
        return {
            "date":         today,
            "strategy_pair": f"{sig.long_sym} / {sig.short_sym}",
            "pair_name":    sig.pair_name,
            "direction":    sig.direction,
            "entry_zscore": round(sig.zscore, 3),
            "ml_score":     ml_score,
            "confidence":   int(w_score * 100),
            "agent_votes":  {"yes_count": voting.yes_votes, "no_count": voting.no_votes},
            "reason":       f"投票未通过 {voting.yes_votes}/5票，加权分={w_score:.2f}",
            "action":       "REJECT",
        }

    def _write_decision_file(self, today: str, decisions: list[dict]):
        out = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "date":          today,
            "config":        self.cfg.summary(),
            "ml_model":      model_info(),
            "agent_accuracy": self.agent_acc,
            "total_signals":  len(decisions),
            "open_count":     sum(1 for d in decisions if d.get("action") == "OPEN"),
            "reject_count":   sum(1 for d in decisions if d.get("action") == "REJECT"),
            "decisions":      decisions,
        }
        DECISION_FILE.write_text(
            json.dumps(out, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        logger.info(f"[dd] 决策文件已写入: {DECISION_FILE}")
