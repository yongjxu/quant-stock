#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
盘中持仓监控（每 15 分钟由 crontab 调用一次）
- 拉取最新价，检查止盈/止损触达
- 自动平仓并记录到 closed_trades
- 超时持仓（超过 max_hold_days）自动清仓
- 可选：发送系统通知（macOS）

crontab 示例（09:31~14:59 每 15 分钟）：
  */15 9-14 * * 1-5  cd /path/to/quant-stock && python run_monitor.py
  0 15 * * 1-5        cd /path/to/quant-stock && python run_monitor.py
"""
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))

LOG_DIR = BASE_DIR / "data" / "hedge_system" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            LOG_DIR / f"monitor_{datetime.now().strftime('%Y%m%d')}.log",
            encoding="utf-8",
        ),
    ],
)
logger = logging.getLogger("run_monitor")


def _notify(title: str, msg: str):
    """macOS 系统通知（非 Mac 静默忽略）"""
    try:
        os.system(f'osascript -e \'display notification "{msg}" with title "{title}"\'')
    except Exception:
        pass


def _check_real_positions():
    """检查 open_positions（AI 决策持仓）的止盈/止损"""
    from modules.hedge_system.review_engine import update_open_positions
    from modules.hedge_system.config import get_config
    cfg = get_config()

    closed = update_open_positions()
    for t in closed:
        pnl   = t.get("pnl_pct", t.get("pnl", 0)) or 0
        sign  = "+" if pnl > 0 else ""
        emoji = "✅" if pnl > 0 else "❌"
        msg   = f"{emoji} {t.get('pair_name', t.get('pair',''))} | {t.get('exit_reason', t.get('reason',''))} | pnl={sign}{pnl*100:.2f}%"
        logger.info(f"[monitor] 自动平仓: {msg}")
        _notify("对冲系统 · 自动平仓", msg)
    return closed


def _check_paper_positions():
    """检查模拟交易持仓的止盈/止损"""
    from modules.hedge_system.paper_trading import auto_check_positions
    triggered = auto_check_positions()
    for t in triggered:
        sign  = "+" if t.get("pnl_pct", 0) > 0 else ""
        emoji = "✅" if t.get("pnl_pct", 0) > 0 else "❌"
        msg   = f"{emoji} [模拟] {t.get('pair_name','')} | {t.get('reason','')} | pnl={sign}{t.get('pnl_pct',0):.2f}%"
        logger.info(f"[monitor] 模拟平仓: {msg}")
        _notify("模拟交易 · 自动平仓", msg)
    return triggered


def _log_live_pnl():
    """记录当前持仓浮动盈亏概览（仅日志，不平仓）"""
    from modules.hedge_system.daily_decision import get_open_positions
    from modules.hedge_system.review_engine import _fetch_current_price
    positions = get_open_positions()
    if not positions:
        logger.info("[monitor] 当前无持仓")
        return
    logger.info(f"[monitor] 当前持仓 {len(positions)} 对：")
    for pos in positions:
        px_l = _fetch_current_price(pos["long_sym"])
        px_s = _fetch_current_price(pos["short_sym"])
        if px_l > 0 and pos["entry_price_long"] > 0:
            ret_l = (px_l - pos["entry_price_long"]) / pos["entry_price_long"] * 100
            ret_s = (px_s - pos["entry_price_short"]) / pos["entry_price_short"] * 100 if px_s > 0 else 0
            live  = ret_l - ret_s
            logger.info(f"  {pos['pair_name']}: 多{ret_l:+.2f}% 空{ret_s:+.2f}% 净{live:+.2f}%")


def main():
    from modules.hedge_system.trading_calendar import market_status
    st = market_status()

    if not st["is_trading_day"]:
        logger.info(f"[monitor] 今日非交易日，跳过")
        return

    phase = st["phase"]
    if phase not in ("open", "post_market"):
        logger.info(f"[monitor] 当前阶段 {phase}，无需监控")
        return

    logger.info(f"[monitor] 开始盘中检查  {st['now']}  阶段={phase}")

    try:
        real_closed   = _check_real_positions()
    except Exception as e:
        logger.warning(f"[monitor] 真实持仓检查失败: {e}")
        real_closed   = []

    try:
        paper_closed  = _check_paper_positions()
    except Exception as e:
        logger.warning(f"[monitor] 模拟持仓检查失败: {e}")
        paper_closed  = []

    try:
        _log_live_pnl()
    except Exception as e:
        logger.warning(f"[monitor] 浮盈记录失败: {e}")

    logger.info(
        f"[monitor] 完成：真实平仓 {len(real_closed)} 笔，"
        f"模拟平仓 {len(paper_closed)} 笔"
    )


if __name__ == "__main__":
    main()
