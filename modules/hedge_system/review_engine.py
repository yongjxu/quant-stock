# -*- coding: utf-8 -*-
"""
复盘进化模块：每日收盘后自动执行
1. 更新持仓盈亏，关闭已触达止盈/止损的仓位
2. LLM 分析每笔交易的盈亏原因
3. 诊断代理准确率，识别系统性误判
4. 动态调整阈值（Z入场、动量、止损等）
5. 把新经验写入知识库
6. 触发模型重训（如有足够新样本）
"""
import json
import logging
import sqlite3
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from modules.hedge_system.config import DB_TRADES, DB_SYSTEM, DATA_DIR, get_config, reload_config
DB_FILE = DB_TRADES   # 向后兼容
from modules.hedge_system.knowledge_base import add_lesson, get_recent_lessons
from modules.hedge_system.agent_memory import (
    update_outcomes, diagnose_agents, get_weakest_agent, get_agent_accuracy,
    save_diagnostics_snapshot,
)
from modules.hedge_system.feature_engineer import (
    record_training_sample, train_model
)

logger = logging.getLogger(__name__)

REVIEW_LOG_FILE = DATA_DIR / "review_log.jsonl"


# ══════════════════════════════════════════════════════════════════
# 持仓盈亏更新
# ══════════════════════════════════════════════════════════════════

def _get_conn():
    """trades.db — open_positions + closed_trades"""
    conn = sqlite3.connect(str(DB_TRADES))
    conn.row_factory = sqlite3.Row
    return conn


def _get_system_conn():
    """system.db — evolution_log"""
    from modules.hedge_system.app_settings import _get_conn as _sys_conn
    return _sys_conn()


def _fetch_current_price(symbol: str) -> float:
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period="2d", interval="1d", auto_adjust=True)
        return float(hist["Close"].dropna().iloc[-1])
    except Exception:
        return 0.0


def _auto_blacklist_check(conn, pair_name: str, long_sym: str, short_sym: str):
    """连续 3 笔亏损则自动加入黑名单"""
    try:
        rows = conn.execute(
            """SELECT pnl_pct FROM closed_trades WHERE pair_name=?
               ORDER BY date_close DESC LIMIT 3""",
            (pair_name,)
        ).fetchall()
        if len(rows) >= 3 and all(r["pnl_pct"] < 0 for r in rows):
            from modules.hedge_system.knowledge_base import add_blacklist
            reason = f"连续3笔亏损（最近:{rows[0]['pnl_pct']:+.2f}%）"
            add_blacklist(long_sym,  reason)
            add_blacklist(short_sym, reason)
            logger.warning(f"[rv] 自动黑名单：{pair_name} — {reason}")
    except Exception as e:
        logger.debug(f"[rv] blacklist_check: {e}")


def update_open_positions() -> list[dict]:
    """
    获取所有持仓的当前价格，计算实时盈亏。
    触达止盈/止损/超期则自动平仓。
    每笔平仓在单个事务内原子写入 closed_trades + 更新 open_positions。
    Returns: 已平仓的交易列表
    """
    conn  = _get_conn()
    opens = conn.execute("SELECT * FROM open_positions WHERE status='open'").fetchall()
    closed = []
    today  = datetime.now().strftime("%Y-%m-%d")

    for pos in opens:
        pos = dict(pos)
        try:
            long_px  = _fetch_current_price(pos["long_sym"])
            short_px = _fetch_current_price(pos["short_sym"])

            if long_px <= 0 or short_px <= 0:
                continue

            entry_long  = pos["entry_price_long"]
            entry_short = pos["entry_price_short"]
            direction   = pos.get("direction", "")

            long_ret  = (long_px  - entry_long)  / entry_long  if entry_long  > 0 else 0
            short_ret = (short_px - entry_short) / entry_short if entry_short > 0 else 0

            pnl_gross = long_ret - short_ret if "多" in direction else short_ret - long_ret
            cost_rt   = get_config().cost_rt
            pnl_net   = pnl_gross - cost_rt

            stop = pos["stop_loss_pct"]
            tp   = pos["take_profit_pct"]

            from datetime import date as _date
            date_open = _date.fromisoformat(pos["date_open"])
            hold_days = (_date.today() - date_open).days

            exit_reason = None
            if pnl_net >= tp:
                exit_reason = "take_profit"
            elif pnl_net <= -stop:
                exit_reason = "stop_loss"
            elif hold_days >= get_config().max_hold_days:
                exit_reason = "max_hold"
            elif datetime.now().weekday() == 4:
                exit_reason = "forced_weekend"

            if exit_reason:
                # ── 原子事务：closed_trades INSERT + open_positions UPDATE ──
                try:
                    conn.execute("BEGIN")
                    conn.execute("""
                        INSERT OR REPLACE INTO closed_trades
                        (trade_id,date_open,date_close,pair_name,signal_type,direction,
                         long_sym,short_sym,pnl_pct,pnl_gross,
                         exit_price_long,exit_price_short,
                         exit_reason,hold_days,entry_zscore,ml_score,yes_votes,features_json)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (pos["trade_id"], pos["date_open"], today,
                         pos["pair_name"], pos.get("signal_type",""), direction,
                         pos["long_sym"], pos["short_sym"],
                         round(pnl_net * 100, 4), round(pnl_gross * 100, 4),
                         round(long_px, 4), round(short_px, 4),
                         exit_reason, hold_days,
                         pos.get("entry_zscore", 0), pos.get("ml_score", 0),
                         pos.get("yes_votes", 0), pos.get("features_json", "{}"))
                    )
                    conn.execute(
                        "UPDATE open_positions SET status='closed' WHERE trade_id=?",
                        (pos["trade_id"],)
                    )
                    conn.execute("COMMIT")
                except Exception as tx_err:
                    conn.execute("ROLLBACK")
                    logger.error(f"[rv] 平仓事务回滚 {pos['trade_id']}: {tx_err}")
                    continue

                pos["pnl_net"]    = pnl_net
                pos["pnl_gross"]  = pnl_gross
                pos["exit_reason"]= exit_reason
                pos["hold_days"]  = hold_days
                pos["long_px"]    = long_px
                pos["short_px"]   = short_px
                closed.append(pos)

                # 连续亏损自动黑名单
                _auto_blacklist_check(conn, pos["pair_name"],
                                      pos["long_sym"], pos["short_sym"])

                logger.info(
                    f"[rv] 平仓 {pos['pair_name']} "
                    f"net={pnl_net*100:+.2f}% gross={pnl_gross*100:+.2f}% "
                    f"原因={exit_reason}"
                )

        except Exception as e:
            logger.warning(f"[rv] 更新持仓 {pos.get('pair_name','')} 失败: {e}")

    conn.close()
    return closed


# ══════════════════════════════════════════════════════════════════
# LLM 复盘分析
# ══════════════════════════════════════════════════════════════════

def _llm_review_trade(trade: dict, api_key: str, provider: str) -> str:
    """调用 LLM 分析单笔交易的盈亏原因，返回 Markdown 复盘文本"""
    if not api_key:
        return _rule_review_trade(trade)

    prompt = f"""
你是专业量化套利复盘分析师。请分析以下这笔对冲套利交易：

**标的**: {trade.get('pair_name')} ({trade.get('direction')})
**入场 Z-score**: {trade.get('entry_zscore')}
**ML质量分**: {trade.get('ml_score')}
**AI投票**: {trade.get('yes_votes')}/5票
**持仓天数**: {trade.get('hold_days')}日
**平仓原因**: {trade.get('exit_reason')}
**实际盈亏**: {trade.get('pnl_net', 0) * 100:+.2f}%
**市场环境**: {trade.get('features', {}).get('regime_high_vol', 0) and 'high_vol' or '正常'}

请从以下角度分析（每点30字内）：
1. 盈亏主因
2. 哪个智能体判断最准确/最差
3. 可优化的参数（Z阈值、止损、持仓天数）
4. 下次同类信号的操作建议

JSON格式输出：
{{"main_reason": "", "best_agent": "", "worst_agent": "", "param_suggest": "", "next_action": ""}}
"""
    try:
        if provider == "openai":
            from openai import OpenAI
            r = OpenAI(api_key=api_key).chat.completions.create(
                model="gpt-4o-mini", max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            return r.choices[0].message.content
        else:
            import anthropic
            r = anthropic.Anthropic(api_key=api_key).messages.create(
                model="claude-haiku-4-5-20251001", max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            return r.content[0].text
    except Exception as e:
        logger.warning(f"[rv] LLM复盘失败: {e}")
        return _rule_review_trade(trade)


def _rule_review_trade(trade: dict) -> str:
    """无 API Key 时的规则复盘"""
    pnl      = trade.get("pnl_net", 0) * 100
    reason   = trade.get("exit_reason", "")
    z        = abs(trade.get("entry_zscore", 0))
    ml       = trade.get("ml_score", 0.5)
    hold     = trade.get("hold_days", 0)

    if pnl > 0:
        main = f"盈利{pnl:+.2f}%，均值回归成功"
        if reason == "take_profit": main += "，止盈执行良好"
        suggest = "当前参数有效，保持"
    else:
        main = f"亏损{pnl:+.2f}%，"
        if reason == "stop_loss": main += "止损触发"
        elif reason == "max_hold": main += "超期平仓"
        elif reason == "forced_weekend": main += "周末强平"
        if z > 2.0: suggest = "Z-score偏高可能存在结构性偏移，考虑降低z阈值至1.2"
        elif ml < 0.55: suggest = "ML质量分较低，建议提高ml_min_score到0.60"
        else: suggest = "市场环境可能不适合，增强市场环境代理权重"

    return json.dumps({
        "main_reason": main,
        "best_agent": "市场环境智能体" if pnl > 0 else "技术面智能体",
        "worst_agent": "策略智能体" if pnl < 0 else "资金面智能体",
        "param_suggest": suggest,
        "next_action": "继续执行" if pnl > 0 else "谨慎观望，等待更强信号",
    }, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════
# 参数进化（动态调整阈值）
# ══════════════════════════════════════════════════════════════════

def evolve_parameters(api_key: str = "", provider: str = "anthropic") -> dict:
    """
    基于最近 evolve_window 笔交易，动态调整系统阈值。
    返回调整摘要 dict。
    """
    cfg     = get_config()
    window  = cfg.evolve_window
    changes = {}

    try:
        conn  = _get_conn()
        rows  = conn.execute(
            """SELECT pnl_pct, exit_reason, entry_zscore, ml_score, features_json
               FROM closed_trades ORDER BY date_close DESC LIMIT ?""",
            (window,)
        ).fetchall()
        conn.close()
    except Exception:
        return {}

    if len(rows) < 5:
        logger.info("[rv] 交易样本不足5笔，跳过参数进化")
        return {}

    pnl_list  = [r["pnl_pct"] for r in rows]
    win_rate  = sum(1 for p in pnl_list if p > 0) / len(pnl_list)
    avg_pnl   = np.mean(pnl_list)
    max_dd    = min(pnl_list)

    # 解析特征数据用于分析
    import json as _json
    feat_rows = []
    for r in rows:
        try:
            f = _json.loads(r["features_json"]) if r["features_json"] else {}
            f["pnl_pct"] = r["pnl_pct"]
            feat_rows.append(f)
        except Exception:
            pass

    win_feats  = [f for f in feat_rows if f["pnl_pct"] > 0]
    lose_feats = [f for f in feat_rows if f["pnl_pct"] <= 0]

    def _avg(lst, key):
        vals = [x.get(key) or 0 for x in lst]
        return sum(vals)/len(vals) if vals else 0

    # ── 规则1：胜率 < 50% → 收紧 Z 入场阈值，上限放宽到 2.5 ─────────
    # 同时根据胜/败均值自适应调整
    z_ceil = 2.5
    if win_rate < 0.50 and cfg.ab_z_entry < z_ceil:
        # 如果胜者 zscore_abs 均值比当前阈值高 0.3+，步长加倍
        w_z = _avg(win_feats, "zscore_abs")
        step = 0.2 if (w_z - cfg.ab_z_entry > 0.3) else 0.1
        new_z = round(min(cfg.ab_z_entry + step, z_ceil), 1)
        changes["ab_z_entry"] = (cfg.ab_z_entry, new_z,
                                  f"胜率{win_rate:.0%}<50%，胜者Z均值{w_z:.2f}，收紧阈值")
        cfg.ab_z_entry = new_z

    # ── 规则2：胜率 > 70% → 适当放宽 Z 入场阈值（增加交易频率）────
    elif win_rate > 0.70 and cfg.ab_z_entry > 1.2:
        new_z = round(max(cfg.ab_z_entry - 0.1, 1.2), 1)
        changes["ab_z_entry"] = (cfg.ab_z_entry, new_z, f"胜率{win_rate:.0%}>70%，放宽Z阈值")
        cfg.ab_z_entry = new_z

    # ── 规则3：频繁止损（>40%） → 放宽止损或减小仓位 ───────────────
    stop_rate = sum(1 for r in rows if r["exit_reason"] == "stop_loss") / len(rows)
    if stop_rate > 0.4 and cfg.max_risk_pct > 0.01:
        new_risk = round(max(cfg.max_risk_pct - 0.005, 0.01), 3)
        changes["max_risk_pct"] = (cfg.max_risk_pct, new_risk, f"止损率{stop_rate:.0%}>40%，缩小风险敞口")
        cfg.max_risk_pct = new_risk

    # ── 规则4：ML分多次 < 0.55 的交易仍盈利 → 降低 ML 门槛 ─────────
    ml_false_neg = [r for r in rows if (r["ml_score"] or 0) < 0.55 and r["pnl_pct"] > 0]
    if len(ml_false_neg) > len(rows) * 0.3 and cfg.ml_min_score > 0.50:
        new_ml = round(cfg.ml_min_score - 0.02, 2)
        changes["ml_min_score"] = (cfg.ml_min_score, new_ml, "ML误拦截率高，降低门槛")
        cfg.ml_min_score = new_ml

    # ── 规则5：频繁超期 → 缩短持仓天数 ─────────────────────────────
    maxhold_rate = sum(1 for r in rows if r["exit_reason"] == "max_hold") / len(rows)
    if maxhold_rate > 0.3 and cfg.max_hold_days > 2:
        changes["max_hold_days"] = (cfg.max_hold_days, cfg.max_hold_days - 1,
                                     f"超期率{maxhold_rate:.0%}>30%，缩短持仓")
        cfg.max_hold_days -= 1

    # ── 规则6：低流动性标的亏损偏多 → 提高成交额门槛 ────────────────
    if len(win_feats) >= 3 and len(lose_feats) >= 3:
        w_tv = _avg(win_feats, "turnover_m")
        l_tv = _avg(lose_feats, "turnover_m")
        cur_min = getattr(cfg, "min_turnover_m", 500)
        # 败者成交额均值 < 胜者的70%，说明流动性是关键因子
        if l_tv < w_tv * 0.70 and cur_min < w_tv * 0.5:
            new_tv = round(min(w_tv * 0.5, 5000), -2)   # 取胜者均值的50%，上限5000M
            if new_tv > cur_min:
                changes["min_turnover_m"] = (cur_min, new_tv,
                    f"败者成交额均值{l_tv:.0f}M vs 胜者{w_tv:.0f}M，提高流动性门槛")
                cfg.min_turnover_m = new_tv

    # ── 保存更新后的配置 + 写入进化日志 ─────────────────────────
    if changes:
        cfg.last_evolved    = datetime.now().strftime("%Y-%m-%d %H:%M")
        cfg.evolution_count += 1
        cfg.save()
        from modules.hedge_system.config import invalidate_config_cache
        invalidate_config_cache()   # 让下次 get_config() 读最新值
        today = datetime.now().strftime("%Y-%m-%d")
        try:
            log_conn = _get_system_conn()
            for param, (old_val, new_val, reason) in changes.items():
                log_conn.execute("""
                    INSERT INTO evolution_log
                    (date,param_name,value_from,value_to,reason,win_rate,avg_pnl,evolution_count)
                    VALUES(?,?,?,?,?,?,?,?)""",
                    (today, param,
                     float(old_val) if old_val is not None else None,
                     float(new_val) if new_val is not None else None,
                     reason,
                     round(win_rate, 4), round(avg_pnl, 4),
                     cfg.evolution_count)
                )
            log_conn.commit()
            log_conn.close()
        except Exception as _e:
            logger.warning(f"[rv] evolution_log 写入失败: {_e}")
        logger.info(f"[rv] 参数进化完成（第{cfg.evolution_count}次）：{changes}")

    return {
        "stats": {
            "window":    window,
            "win_rate":  round(win_rate, 3),
            "avg_pnl":   round(avg_pnl, 3),
            "max_dd":    round(max_dd, 3),
            "stop_rate": round(stop_rate, 3),
        },
        "changes": {k: {"from": v[0], "to": v[1], "reason": v[2]}
                    for k, v in changes.items()},
    }


# ══════════════════════════════════════════════════════════════════
# 主复盘函数
# ══════════════════════════════════════════════════════════════════

def run_daily_review(api_key: str = "", provider: str = "anthropic") -> dict:
    """
    每日收盘后执行全量复盘：
    1. 更新持仓价格，触发止盈止损
    2. LLM 分析每笔平仓交易
    3. 更新代理记忆
    4. 参数进化
    5. 写入知识库
    6. 触发模型重训
    """
    today  = datetime.now().strftime("%Y-%m-%d")
    report = {"date": today, "closed_trades": [], "agent_diagnosis": {},
              "evolution": {}, "lessons_added": 0, "model_retrained": False}

    logger.info(f"[rv] === 开始 {today} 收盘复盘 ===")

    # Step 1: 平仓结算
    closed = update_open_positions()
    report["closed_trades_count"] = len(closed)

    # Step 2: 逐笔 LLM 复盘
    for trade in closed:
        # pnl_net / pnl_gross 均为比例，转换为百分比
        pnl_net   = trade.get("pnl_net",   0) * 100   # 扣成本后
        pnl_gross = trade.get("pnl_gross", 0) * 100   # 未扣成本
        trade_id  = trade.get("trade_id", "")

        # 更新代理记忆（传净盈亏%）
        update_outcomes(trade_id, pnl_net)

        # 记录训练样本
        try:
            feat = json.loads(trade.get("features_json", "{}"))
            record_training_sample(
                date=today, pair_name=trade.get("pair_name",""),
                signal_type=trade.get("signal_type","ab_spread"),
                features=feat, label=int(pnl_net > 0), pnl_pct=pnl_net,
                exit_reason=trade.get("exit_reason",""),
                hold_days=trade.get("hold_days", 1),
            )
        except Exception:
            pass

        # LLM 复盘（注入毛/净盈亏以便分析成本影响）
        trade["pnl_gross_pct"] = round(pnl_gross, 4)
        review_text = _llm_review_trade(trade, api_key, provider)
        try:
            review_data = json.loads(review_text) if review_text.strip().startswith("{") else {}
        except Exception:
            review_data = {}

        # 写入知识库
        cat      = "win" if pnl_net > 0 else "loss"
        title    = f"{trade.get('pair_name')} {trade.get('exit_reason')} net={pnl_net:+.2f}%"
        content  = review_data.get("main_reason",
                                    f"{'盈利' if pnl_net>0 else '亏损'} net={pnl_net:+.2f}% gross={pnl_gross:+.2f}%")
        suggest  = review_data.get("param_suggest", "")
        add_lesson(today, cat, title, content, impact=suggest, confidence=0.8)
        report["lessons_added"] += 1

        t_summary = {
            "pair":       trade.get("pair_name"),
            "pnl":        round(pnl_net, 3),
            "pnl_gross":  round(pnl_gross, 3),
            "reason":     trade.get("exit_reason"),
            "review":     review_data,
        }
        report["closed_trades"].append(t_summary)
        logger.info(f"[rv] {trade.get('pair_name')} net={pnl_net:+.2f}% gross={pnl_gross:+.2f}% 复盘完成")

    # Step 3: 代理诊断 + 持久化快照
    diag = diagnose_agents()
    report["agent_diagnosis"] = diag
    save_diagnostics_snapshot(diag)   # 写入 agent_diagnostics 表
    weakest = get_weakest_agent()
    if weakest:
        acc_map = get_agent_accuracy()
        acc     = acc_map.get(weakest, 0)
        if acc < 0.50:
            add_lesson(today, "pattern",
                       f"{weakest}准确率偏低",
                       f"{weakest}最近20笔准确率={acc:.0%}，建议降权或排查误判规律",
                       impact=f"agent_weight_{weakest}")

    # Step 4: 参数进化
    evo = evolve_parameters(api_key, provider)
    report["evolution"] = evo

    # Step 5: 模型重训（有新样本则重训）
    retrained = train_model(force=False)
    report["model_retrained"] = retrained
    if retrained:
        logger.info("[rv] 信号质量模型已重训")

    # 写入复盘日志
    _write_review_log(report)
    reload_config()   # 重新加载可能被更新的配置
    logger.info(f"[rv] 复盘完成：平仓{len(closed)}笔 进化参数{len(evo.get('changes',{}))}项")
    return report


def _write_review_log(report: dict):
    try:
        with open(REVIEW_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(report, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        logger.warning(f"[rv] 写复盘日志失败: {e}")


def load_review_history(n: int = 10) -> list[dict]:
    """读取最近 N 条复盘记录"""
    if not REVIEW_LOG_FILE.exists():
        return []
    try:
        lines = REVIEW_LOG_FILE.read_text(encoding="utf-8").strip().split("\n")
        result = []
        for line in reversed(lines[-n:]):
            if line.strip():
                result.append(json.loads(line))
        return result
    except Exception:
        return []
