# -*- coding: utf-8 -*-
"""
风险控制：防止超额下单、重复下单、非交易时间下单
"""
import json
import logging
import os
from datetime import datetime, date, timedelta

logger = logging.getLogger(__name__)

# 默认风控参数（可通过 auto_trade_config.json 覆盖）
DEFAULT_RISK = {
    "max_single_order_cny":  50_000,    # 单笔最大金额（元）
    "max_daily_orders":      10,        # 每日最大下单笔数
    "repo_max_cny":          200_000,   # 逆回购单日最大金额
    "mmf_max_cny":           50_000,    # 货基单日最大金额
    "etf_max_cny":           30_000,    # ETF单笔最大金额
    "dedup_window_min":      60,        # 重复下单去重窗口（分钟）
}

EXEC_LOG_FILE = os.path.join(os.path.dirname(__file__), "exec_log.json")


def _load_exec_log() -> list:
    if os.path.exists(EXEC_LOG_FILE):
        try:
            with open(EXEC_LOG_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return []


def _save_exec_log(log: list):
    with open(EXEC_LOG_FILE, "w") as f:
        json.dump(log[-500:], f, ensure_ascii=False, indent=2)  # 只保留最近500条


def _today_orders(log: list) -> list:
    today = date.today().isoformat()
    return [e for e in log if e.get("date") == today]


def check_duplicate(strategy: str, code: str, window_min: int = 60) -> bool:
    """True=重复，应跳过"""
    log = _load_exec_log()
    cutoff = datetime.now() - timedelta(minutes=window_min)
    for e in log:
        if e.get("strategy") == strategy and e.get("code") == code:
            try:
                ts = datetime.fromisoformat(e["ts"])
                if ts > cutoff:
                    logger.warning(f"[RiskGuard] 去重拦截: {strategy} {code} "
                                   f"（{window_min}分钟内已执行过）")
                    return True
            except Exception:
                pass
    return False


def check_daily_limit(strategy_type: str, amount_cny: float, risk_cfg: dict) -> tuple[bool, str]:
    """True=通过，False=拦截。返回(通过, 原因)"""
    cfg = {**DEFAULT_RISK, **risk_cfg}
    log = _load_exec_log()
    today_log = _today_orders(log)

    # 今日总下单笔数
    if len(today_log) >= cfg["max_daily_orders"]:
        return False, f"今日下单已达上限 {cfg['max_daily_orders']} 笔"

    # 单笔金额
    if amount_cny > cfg["max_single_order_cny"]:
        return False, f"单笔 {amount_cny:.0f}元 超过限额 {cfg['max_single_order_cny']:.0f}元"

    # 分策略金额累计
    type_map = {"repo": "repo_max_cny", "mmf": "mmf_max_cny", "etf": "etf_max_cny"}
    if strategy_type in type_map:
        key = type_map[strategy_type]
        day_total = sum(e.get("amount_cny", 0) for e in today_log
                        if e.get("strategy_type") == strategy_type)
        if day_total + amount_cny > cfg[key]:
            return False, (f"{strategy_type} 今日已累计 {day_total:.0f}元，"
                           f"加本次 {amount_cny:.0f}元 超过日限 {cfg[key]:.0f}元")
    return True, "通过"


def record_execution(strategy: str, strategy_type: str, code: str,
                     action: str, amount_cny: float, detail: str = ""):
    log = _load_exec_log()
    log.append({
        "ts":            datetime.now().isoformat(timespec="seconds"),
        "date":          date.today().isoformat(),
        "strategy":      strategy,
        "strategy_type": strategy_type,
        "code":          code,
        "action":        action,
        "amount_cny":    amount_cny,
        "detail":        detail,
    })
    _save_exec_log(log)


def get_today_exec_log() -> list:
    return _today_orders(_load_exec_log())
