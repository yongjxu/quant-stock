#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
每日自动运行脚本：
  盘前 09:00 → 决策模块（输出 decision_today.json）
  收盘 15:30 → 复盘模块（盈亏结算 + 参数进化 + 模型重训）

使用方式：
  python run_daily_hedge.py --mode decision   # 盘前决策
  python run_daily_hedge.py --mode review     # 收盘复盘
  python run_daily_hedge.py --mode full       # 两者都跑（调试用）
  python run_daily_hedge.py --mode train      # 仅重训ML模型

配置 API Key（任选其一）：
  export ANTHROPIC_API_KEY=sk-ant-xxxx
  export OPENAI_API_KEY=sk-xxxx
  python run_daily_hedge.py --provider openai --mode decision

定时任务（crontab）示例：
  0 9 * * 1-5  cd /path/to/quant-stock && python run_daily_hedge.py --mode decision
  30 15 * * 1-5 cd /path/to/quant-stock && python run_daily_hedge.py --mode review
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# ── 路径设置 ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))

# ── 日志配置 ──────────────────────────────────────────────────────
LOG_DIR = BASE_DIR / "data" / "hedge_system" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            LOG_DIR / f"hedge_{datetime.now().strftime('%Y%m%d')}.log",
            encoding="utf-8"
        ),
    ],
)
logger = logging.getLogger("run_daily_hedge")


def _get_api_key(provider: str) -> str:
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
    else:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        logger.warning(f"[main] 未找到 {provider.upper()}_API_KEY 环境变量，将使用规则代理")
    return key


def _load_stock_universe() -> tuple[list[str], dict[str, str]]:
    """加载股票池（从 app 的持久化列表读取）"""
    from modules.utils import load_stock_list, load_stock_names
    try:
        symbols  = load_stock_list()
        name_map = load_stock_names()
        logger.info(f"[main] 股票池：{len(symbols)} 只")
        return symbols, name_map
    except Exception as e:
        logger.warning(f"[main] 加载股票池失败，使用默认龙头股: {e}")
        default = [
            "600519.SS", "000858.SZ", "601318.SS", "600036.SS",
            "000333.SZ", "600276.SS", "601888.SS", "002415.SZ",
        ]
        return default, {}


# ══════════════════════════════════════════════════════════════════
# 模式：盘前决策
# ══════════════════════════════════════════════════════════════════

def run_decision(capital: float, api_key: str, provider: str):
    logger.info("=" * 60)
    logger.info(f"[决策] 开始盘前决策  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    logger.info("=" * 60)

    from modules.hedge_system.config import get_config
    from modules.hedge_system.feature_engineer import model_info, train_model
    from modules.hedge_system.daily_decision import DailyDecisionEngine

    cfg = get_config()
    if capital:
        cfg.capital = capital
        cfg.save()

    # 冷启动：如果模型未训练，尝试从已有回测数据生成训练样本
    mi = model_info()
    if not mi["trained"]:
        logger.info("[决策] ML模型未训练，尝试从历史回测生成训练样本…")
        _bootstrap_training_data()
        train_model(force=True)

    symbols, name_map = _load_stock_universe()

    engine    = DailyDecisionEngine(
        capital=cfg.capital,
        api_key=api_key,
        provider=provider,
        symbols=symbols,
        name_map=name_map,
    )
    decisions = engine.run()

    # ── 打印决策摘要 ──────────────────────────────────────────────
    open_d  = [d for d in decisions if d.get("action") == "OPEN"]
    reject_d = [d for d in decisions if d.get("action") == "REJECT"]

    print("\n" + "=" * 60)
    print(f"📅 今日决策汇总  {datetime.now().strftime('%Y-%m-%d')}")
    print("=" * 60)
    print(f"✅ 开仓信号：{len(open_d)} 个")
    print(f"❌ 拒绝信号：{len(reject_d)} 个")
    print()

    for d in open_d:
        print(f"  【开仓】{d['pair_name']} | {d['direction']}")
        print(f"    多: {d['direction_long']} ¥{d['entry_price']['long']:.3f}")
        print(f"    空: {d['direction_short']} ¥{d['entry_price']['short']:.3f}")
        print(f"    仓位: ¥{d['position_size']:,}  止盈: {d['take_profit']}  止损: {d['stop_loss']}")
        print(f"    ML分: {d['ml_score']:.3f}  投票: {d['agent_votes']['yes_count']}/5  置信度: {d['confidence']}%")
        print(f"    理由: {d['reason'][:80]}")
        print()

    for d in reject_d:
        print(f"  【拒绝】{d['pair_name']} Z={d['entry_zscore']} ML={d['ml_score']:.3f} {d['reason'][:60]}")

    from modules.hedge_system.config import DECISION_FILE
    print(f"\n📄 完整决策文件：{DECISION_FILE}")
    return decisions


# ══════════════════════════════════════════════════════════════════
# 模式：收盘复盘
# ══════════════════════════════════════════════════════════════════

def run_review(api_key: str, provider: str):
    logger.info("=" * 60)
    logger.info(f"[复盘] 开始收盘复盘  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    logger.info("=" * 60)

    from modules.hedge_system.review_engine import run_daily_review

    report = run_daily_review(api_key=api_key, provider=provider)

    print("\n" + "=" * 60)
    print(f"📊 收盘复盘报告  {report['date']}")
    print("=" * 60)
    print(f"平仓交易：{report.get('closed_trades_count', 0)} 笔")
    print(f"新增经验：{report.get('lessons_added', 0)} 条")
    print(f"模型重训：{'✅' if report.get('model_retrained') else '⏭跳过'}")

    evo = report.get("evolution", {})
    changes = evo.get("changes", {})
    stats   = evo.get("stats", {})
    if stats:
        print(f"\n📈 近期表现：胜率={stats.get('win_rate',0):.0%}  "
              f"均盈亏={stats.get('avg_pnl',0):+.2f}%  "
              f"止损率={stats.get('stop_rate',0):.0%}")
    if changes:
        print(f"\n⚙️ 参数进化（{len(changes)}项）：")
        for param, info in changes.items():
            print(f"  {param}: {info['from']} → {info['to']}  ({info['reason']})")
    else:
        print("\n✅ 参数无需调整")

    print("\n🤖 代理表现：")
    for agent, info in report.get("agent_diagnosis", {}).items():
        if isinstance(info, dict):
            print(f"  {agent}: 准确率={info.get('accuracy',0):.0%}  "
                  f"偏向={info.get('bias','')}  {info.get('recommendation','')}")

    for t in report.get("closed_trades", []):
        sign = "+" if t["pnl"] > 0 else ""
        print(f"\n  [{'+' if t['pnl']>0 else '-'}] {t['pair']} | "
              f"pnl={sign}{t['pnl']:.2f}% | {t['reason']}")
        rv = t.get("review", {})
        if rv:
            print(f"      复盘: {rv.get('main_reason','')[:80]}")
            print(f"      建议: {rv.get('param_suggest','')[:80]}")

    return report


# ══════════════════════════════════════════════════════════════════
# 冷启动：从回测历史生成初始训练样本
# ══════════════════════════════════════════════════════════════════

def _bootstrap_training_data(progress_cb=None) -> int:
    """
    用历史回测数据初始化训练样本。
    - 遍历全部 AB 对，不调用 LLM（速度快）
    - 样本仍不足 15 条时补充合成样本兜底
    - progress_cb(pair_name, done, total): 可选进度回调
    返回写入的总样本数。
    """
    logger.info("[bootstrap] 开始生成初始训练样本…")
    from modules.qlib_hedge_engine import QlibHedgeEngine
    from modules.qlib_signals import AB_PAIRS
    from modules.hedge_system.feature_engineer import (
        record_training_sample, count_training_samples, generate_synthetic_samples,
    )
    from modules.hedge_system.config import get_config

    cfg    = get_config()
    engine = QlibHedgeEngine(capital=cfg.capital)
    pairs  = list(AB_PAIRS.keys())
    real_total = 0

    for idx, pair_name in enumerate(pairs):
        if progress_cb:
            progress_cb(pair_name, idx, len(pairs))
        try:
            result = engine.backtest(
                pair_name, period="3y",
                use_llm_simulation=False,   # 不调 LLM，纯量化
            )
            if not result.get("success"):
                logger.info(f"[bootstrap] {pair_name} 回测失败: {result.get('message','')}")
                continue

            trades = result.get("trades", [])
            logger.info(f"[bootstrap] {pair_name} → {len(trades)} 笔交易")

            for t in trades:
                try:
                    # 从 TradeRecord 的真实数据构建特征
                    feat = {
                        "zscore":             getattr(t, "entry_zscore", 0),
                        "zscore_abs":         abs(getattr(t, "entry_zscore", 0)),
                        "spread_pct":         abs(getattr(t, "entry_zscore", 0)) * 1.5,
                        "corr_20d":           getattr(t, "corr_20d", 0.4),
                        "stock_vol_20d":      getattr(t, "stock_vol", 0.25),
                        "index_vol_20d":      getattr(t, "index_vol", 0.18),
                        "vol_ratio":          getattr(t, "vol_ratio", 1.4),
                        "turnover_m":         getattr(t, "avg_turnover_m", 500),
                        "liquidity_ok":       int(getattr(t, "liquidity_ok", True)),
                        "regime_high_vol":    int(getattr(t, "market_regime", "") == "high_vol"),
                        "regime_trending":    int(getattr(t, "market_regime", "") == "trending"),
                        "regime_low_vol":     int(getattr(t, "market_regime", "") == "low_vol"),
                        "regime_oscillating": int(getattr(t, "market_regime", "oscillating") == "oscillating"),
                        "day_of_week":        2,
                        "month":              6,
                        "recent_win_rate":    0.55,
                        "agent_avg_acc":      0.60,
                    }
                    record_training_sample(
                        date=t.entry_date, pair_name=t.pair_name,
                        signal_type=t.signal_type, features=feat,
                        label=int(t.pnl_pct > 0), pnl_pct=t.pnl_pct,
                        exit_reason=t.exit_reason, hold_days=t.hold_days,
                    )
                    real_total += 1
                except Exception as te:
                    logger.debug(f"[bootstrap] 样本写入失败 {pair_name}: {te}")

        except Exception as e:
            logger.warning(f"[bootstrap] {pair_name} 异常: {e}")

    logger.info(f"[bootstrap] 真实回测样本：{real_total} 条")

    # 如果真实样本仍不足 15 条，补充合成样本
    current = count_training_samples()
    if current < 15:
        need    = max(60, 15 - current + 45)   # 至少生成 60 条
        synth   = generate_synthetic_samples(n=need)
        logger.info(f"[bootstrap] 补充合成样本 {synth} 条（真实样本不足）")
        return real_total + synth

    return real_total


# ══════════════════════════════════════════════════════════════════
# CLI 入口
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="对冲套利系统每日运行")
    parser.add_argument("--mode", choices=["decision", "review", "full", "train", "status"],
                        default="decision", help="运行模式")
    parser.add_argument("--capital", type=float, default=None,
                        help="总资金（元），默认使用配置文件中的值")
    parser.add_argument("--provider", choices=["anthropic", "openai", "rule"],
                        default="anthropic", help="LLM 服务商（rule=不调API）")
    parser.add_argument("--evolve", action="store_true",
                        help="强制执行参数进化（review 模式自动执行）")
    parser.add_argument("--force", action="store_true",
                        help="强制运行，忽略交易日历检查")
    args = parser.parse_args()

    # ── 交易日历检查 ──────────────────────────────────────────────
    if not args.force and args.mode in ("decision", "review", "full"):
        from modules.hedge_system.trading_calendar import is_trading_day, market_status
        from datetime import date as _date
        if not is_trading_day(_date.today()):
            logger.info(f"[main] 今日非A股交易日，跳过（--force 可强制运行）")
            return
        st = market_status()
        # decision 在盘前运行时给出提示，但不阻止（允许提前手动触发）
        logger.info(f"[main] 交易日 {st['today']}  市场阶段: {st['phase']}")

    provider = args.provider if args.provider != "rule" else "anthropic"
    api_key  = "" if args.provider == "rule" else _get_api_key(provider)

    if args.mode == "status":
        from modules.hedge_system.config import get_config
        from modules.hedge_system.feature_engineer import model_info
        from modules.hedge_system.agent_memory import get_agent_accuracy
        from modules.hedge_system.daily_decision import get_open_positions
        cfg = get_config()
        print("\n=== 系统状态 ===")
        print(f"配置: {cfg.summary()}")
        print(f"ML模型: {model_info()}")
        print(f"代理准确率: {get_agent_accuracy()}")
        positions = get_open_positions()
        print(f"持仓: {len(positions)} 对  {[p.get('pair_name') for p in positions]}")
        return

    if args.mode in ("decision", "full"):
        run_decision(args.capital, api_key, provider)

    if args.mode in ("review", "full"):
        run_review(api_key, provider)

    if args.mode == "train":
        from modules.hedge_system.feature_engineer import train_model, model_info
        _bootstrap_training_data()
        ok = train_model(force=True)
        print(f"模型训练：{'成功' if ok else '失败（样本不足）'}")
        print(f"模型信息：{model_info()}")


if __name__ == "__main__":
    main()
