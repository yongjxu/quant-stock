#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
套利策略自动执行入口
用法：
  python run_auto_arb.py               # dry_run 模式，只记录不下单
  python run_auto_arb.py --live        # 真实下单（需配置 broker_config.json）
  python run_auto_arb.py --live --broker easytrader
  python run_auto_arb.py --live --broker qmt

crontab 配置示例（run_auto_arb 每天14:48触发逆回购）：
  48 14 * * 1-5  cd /path/to/quant-stock && python run_auto_arb.py --live --strategies repo
  55 14 * * 1-5  cd /path/to/quant-stock && python run_auto_arb.py --live --strategies mmf
  31  9 * * 1-5  cd /path/to/quant-stock && python run_auto_arb.py --live --strategies etf_spread
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime, date

# 项目根路径
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(ROOT, "auto_arb.log"), encoding="utf-8"),
    ],
)
logger = logging.getLogger("auto_arb")


# ── 默认资金配置（可在 auto_trade_config.json 中覆盖） ──────────────
DEFAULT_CAPITAL = {
    "repo_amount_cny":       100_000,   # 逆回购每次投入（元）
    "mmf_amount_cny":         10_000,   # 货基每次投入
    "etf_spread_amount_cny":  20_000,   # ETF价差每次投入
}

CAPITAL_FILE = os.path.join(ROOT, "modules", "auto_trade", "auto_trade_config.json")
BROKER_CFG_FILE = os.path.join(ROOT, "modules", "auto_trade", "broker_config.json")


def load_capital_cfg() -> dict:
    if os.path.exists(CAPITAL_FILE):
        try:
            with open(CAPITAL_FILE) as f:
                return {**DEFAULT_CAPITAL, **json.load(f)}
        except Exception:
            pass
    return DEFAULT_CAPITAL.copy()


def check_trading_day() -> bool:
    from modules.hedge_system.trading_calendar import is_trading_day
    return is_trading_day(date.today())


def notify(msg: str):
    """macOS 系统通知"""
    try:
        import subprocess
        subprocess.run(["osascript", "-e",
                        f'display notification "{msg}" with title "套利自动交易"'],
                       check=False)
    except Exception:
        pass


def run_repo(broker, capital: dict, dry: bool):
    from modules.arb_strategies.repo_mmf import scan_repo_mmf
    signals = [s for s in scan_repo_mmf()
               if s.signal_type in ("逆回购", "联动") and s.urgency == "today"]
    if not signals:
        logger.info("[repo] 今日无逆回购信号（非月末/节前等特殊日）")
        return

    from modules.auto_trade.executor import execute_repo
    amount = capital["repo_amount_cny"]
    for sig in signals[:1]:   # 只执行第一个（避免重复投入）
        logger.info(f"[repo] 触发信号: {sig.name} | 预期{sig.expected_yield:.1f}%年化 "
                    f"| 计息{sig.actual_days}天")
        results = execute_repo(broker, sig, amount_cny=amount)
        for r in results:
            logger.info(str(r))
            if r.success:
                notify(f"✅ 逆回购成功 {r.amount}手 "
                       f"≈{r.amount*1000:.0f}元 利率{r.price:.2f}%")
            else:
                notify(f"❌ 逆回购失败: {r.msg[:40]}")


def run_mmf(broker, capital: dict, dry: bool):
    from modules.arb_strategies.repo_mmf import scan_repo_mmf, _calendar_factor
    factor = _calendar_factor(date.today())
    if not factor["is_pre_holiday"]:
        logger.info("[mmf] 今日非节前，不触发货基套利")
        return

    signals = [s for s in scan_repo_mmf() if s.signal_type == "货基套利"]
    if not signals:
        return

    from modules.auto_trade.executor import execute_mmf
    amount = capital["mmf_amount_cny"]
    for sig in signals[:1]:
        logger.info(f"[mmf] 触发: {sig.name} | 节前+{sig.actual_days-1}天计息")
        results = execute_mmf(broker, sig, amount_cny=amount)
        for r in results:
            logger.info(str(r))
            if r.success:
                notify(f"✅ 货基买入 {r.amount}份 ≈{r.amount:.0f}元")


def run_etf_spread(broker, capital: dict, dry: bool):
    from modules.arb_strategies.same_index_etf import scan_same_index_spread
    signals = scan_same_index_spread()
    high_sigs = [s for s in signals if s.confidence == "high" and s.profit_est > 0.15]
    if not high_sigs:
        logger.info("[etf_spread] 无高置信度同指数ETF价差信号")
        return

    from modules.auto_trade.executor import execute_etf_spread
    amount = capital["etf_spread_amount_cny"]
    for sig in high_sigs[:2]:  # 最多同时操作2组
        logger.info(f"[etf_spread] {sig.index_name} 偏离{sig.spread_pct:.3f}% "
                    f"买入{sig.buy_name}")
        results = execute_etf_spread(broker, sig, amount_cny=amount)
        for r in results:
            logger.info(str(r))


def run_etf_premium_alert(dry: bool):
    """跨境ETF不自动下单，只发通知提醒人工操作"""
    from modules.arb_strategies.etf_premium import scan_etf_premium
    from modules.auto_trade.executor import execute_etf_premium_alert
    signals = [s for s in scan_etf_premium()
               if s.action in ("申购套利", "赎回套利") and s.profit_est > 0.5]
    for sig in signals:
        msg = execute_etf_premium_alert(sig)
        notify(f"⚡ 跨境ETF套利机会: {sig.name} {sig.premium_pct:+.2f}%")
        logger.info(msg)


def main():
    parser = argparse.ArgumentParser(description="套利策略自动执行")
    parser.add_argument("--live",    action="store_true",
                        help="真实下单（默认dry_run仅记录）")
    parser.add_argument("--broker",  default="easytrader",
                        choices=["easytrader", "qmt"],
                        help="券商接入方式（--live时有效）")
    parser.add_argument("--strategies", default="all",
                        help="执行哪些策略，逗号分隔: repo,mmf,etf_spread,etf_premium,all")
    parser.add_argument("--force-date", action="store_true",
                        help="忽略交易日历检查（用于测试）")
    args = parser.parse_args()

    # ── 交易日检查 ────────────────────────────────────────────────
    if not args.force_date and not check_trading_day():
        logger.info(f"[main] {date.today()} 非交易日，跳过")
        return

    # ── 加载 Broker ───────────────────────────────────────────────
    mode = args.broker if args.live else "dry_run"
    logger.info(f"[main] 启动 | 模式={mode} | 策略={args.strategies} "
                f"| 时间={datetime.now().strftime('%H:%M:%S')}")

    from modules.auto_trade.broker import load_broker
    try:
        broker = load_broker(mode)
    except Exception as e:
        logger.error(f"[main] Broker 连接失败: {e}")
        notify(f"❌ 自动交易启动失败: {str(e)[:60]}")
        return

    capital = load_capital_cfg()
    dry     = not args.live
    strats  = set(args.strategies.split(","))
    run_all = "all" in strats

    # ── 执行各策略 ─────────────────────────────────────────────────
    if run_all or "repo" in strats:
        try:
            run_repo(broker, capital, dry)
        except Exception as e:
            logger.error(f"[repo] 执行异常: {e}", exc_info=True)

    if run_all or "mmf" in strats:
        try:
            run_mmf(broker, capital, dry)
        except Exception as e:
            logger.error(f"[mmf] 执行异常: {e}", exc_info=True)

    if run_all or "etf_spread" in strats:
        try:
            run_etf_spread(broker, capital, dry)
        except Exception as e:
            logger.error(f"[etf_spread] 执行异常: {e}", exc_info=True)

    if run_all or "etf_premium" in strats:
        try:
            run_etf_premium_alert(dry)
        except Exception as e:
            logger.error(f"[etf_premium] 执行异常: {e}", exc_info=True)

    # ── 输出今日执行摘要 ───────────────────────────────────────────
    from modules.auto_trade.risk_guard import get_today_exec_log
    today_log = get_today_exec_log()
    logger.info(f"[main] 今日已执行 {len(today_log)} 笔操作")
    for entry in today_log:
        logger.info(f"  {entry['ts']} | {entry['strategy']} | "
                    f"{entry['code']} | {entry['action']} | "
                    f"¥{entry['amount_cny']:.0f}")


if __name__ == "__main__":
    main()
