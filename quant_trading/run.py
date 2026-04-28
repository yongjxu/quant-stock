#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
量化交易框架主入口
用法：
  python run.py --mode simulation          # 仿真模式
  python run.py --mode live                # 实盘（首创证券）
  python run.py --mode backtest --start 2024-01-01 --end 2024-12-31
  python run.py --api-only                 # 仅启动 Web API
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

# ── 路径修复（保证子包 import 正常）─────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

import yaml
from dotenv import load_dotenv

# ── 加载配置 ───────────────────────────────────────────────────
def load_config(path: str = "config.yaml") -> dict:
    load_dotenv()
    cfg_path = Path(path)
    if not cfg_path.exists():
        print(f"[WARN] 配置文件 {path} 不存在，使用默认配置")
        return {}
    with open(cfg_path, encoding="utf-8") as f:
        raw = f.read()
    # 替换 ${ENV_VAR} 格式的环境变量
    import re
    for m in re.findall(r"\$\{(\w+)\}", raw):
        val = os.environ.get(m, "")
        raw = raw.replace(f"${{{m}}}", val)
    return yaml.safe_load(raw) or {}


# ── 构建引擎上下文 ──────────────────────────────────────────────
def build_context(cfg: dict, mode: str):
    from core.logger import init_logging
    from db.database import init_db
    from api.deps import EngineContext, set_engine_ctx
    from data.market_data import get_market_data
    from analytics.pnl_tracker import PnLTracker
    from analytics.attribution import AttributionEngine
    from analytics.loss_analyzer import LossAnalyzer
    from ai.ai_optimizer import AIOptimizer

    log_cfg = cfg.get("logging", {})
    init_logging(
        level   = log_cfg.get("level", "INFO"),
        fmt     = log_cfg.get("format", "json"),
        log_file = log_cfg.get("file", "logs/trading.log"),
    )

    from core.logger import get_logger
    log = get_logger("main")
    log.info("system_start", mode=mode, version="1.0.0")

    # 数据库
    init_db(cfg.get("database", {}))

    # 券商
    broker_cfg = cfg.get("broker", {})
    broker_name = broker_cfg.get("name", "mock")
    if mode == "live" and broker_name == "chinaFirst":
        from gateway.chinaFirst_broker import ChinaFirstBroker
        broker = ChinaFirstBroker(broker_cfg)
    else:
        from gateway.mock_broker import MockBroker
        initial_cash = cfg.get("capital", {}).get("total", 500_000)
        broker = MockBroker(initial_cash=initial_cash)

    if not broker.login():
        log.error("broker_login_failed")
        if mode == "live":
            sys.exit(1)

    # 行情管理器
    market_data = get_market_data(interval=cfg.get("data", {}).get("tick_interval", 3))

    # 风控
    from risk.risk_manager import RiskManager
    risk = RiskManager(cfg, broker, market_data)

    # 订单 & 执行
    from execution.order_manager import OrderManager
    from execution.execution_engine import ExecutionEngine
    om     = OrderManager(broker)
    engine = ExecutionEngine(om, risk)
    engine.start()

    # 策略（插件化加载）
    strategies = _load_strategies(cfg, broker, market_data)
    for strat in strategies.values():
        strat.start()

    # 分析模块
    capital = cfg.get("capital", {}).get("total", 500_000)
    pnl     = PnLTracker(broker, capital)
    attr    = AttributionEngine()
    loss    = LossAnalyzer(cfg, broker)
    ai_opt  = AIOptimizer(cfg, pnl, loss, strategies)

    ctx = EngineContext()
    ctx.broker        = broker
    ctx.market_data   = market_data
    ctx.strategies    = strategies
    ctx.risk_manager  = risk
    ctx.order_manager = om
    ctx.exec_engine   = engine
    ctx.pnl_tracker   = pnl
    ctx.attribution   = attr
    ctx.loss_analyzer = loss
    ctx.ai_optimizer  = ai_opt
    set_engine_ctx(ctx)

    return ctx, log


def _load_strategies(cfg: dict, broker, market_data) -> dict:
    """插件化加载策略，根据配置中 enabled=true 的策略"""
    from strategies.strategy_cash_etf import CashETFStrategy
    from strategies.strategy_cross_border_etf import CrossBorderETFStrategy
    from strategies.strategy_cb_arbitrage import CBArbitrageStrategy
    from strategies.strategy_repo import RepoStrategy

    strategy_map = {
        "cash_etf":          CashETFStrategy,
        "cross_border_etf":  CrossBorderETFStrategy,
        "cb_arbitrage":      CBArbitrageStrategy,
        "repo":              RepoStrategy,
    }

    strategies = {}
    strat_cfgs = cfg.get("strategies", {})
    for name, cls in strategy_map.items():
        scfg = strat_cfgs.get(name, {})
        if scfg.get("enabled", False):
            strategies[name] = cls(scfg, broker, market_data)

    return strategies


# ── 主循环 ─────────────────────────────────────────────────────
async def _run_live(ctx, cfg):
    from core.scheduler import start as sched_start, add_cron_job, shutdown
    from core.event_bus import get_bus

    bus = get_bus()
    bus.set_loop(asyncio.get_event_loop())

    # 行情预热
    ctx.market_data.start()

    # 调度器
    sched_start()

    # 每日 09:20 风控重置
    add_cron_job(ctx.risk_manager.reset_daily, "20 09 * * 1-5", "daily_risk_reset")
    # 每日 15:30 损失报告
    add_cron_job(ctx.loss_analyzer.run_daily_analysis, "30 15 * * 1-5", "daily_loss_report")

    # AI 定期优化
    ai_interval = cfg.get("ai", {}).get("optimize_interval", 86400)
    from core.scheduler import add_interval_job
    add_interval_job(ctx.ai_optimizer.get_param_suggest, ai_interval, "ai_optimize")

    print("\n✅ 系统启动完成")
    print(f"   模式: {cfg.get('mode', 'simulation')}")
    print(f"   策略: {list(ctx.strategies.keys())}")
    print(f"   API : http://0.0.0.0:{cfg.get('api', {}).get('port', 8080)}")
    print("   按 Ctrl+C 停止\n")

    try:
        while True:
            await asyncio.sleep(60)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\n正在停止...")
        ctx.market_data.stop()
        shutdown()


def _run_backtest(cfg: dict, start: str, end: str):
    from backtest.backtester import Backtester
    from strategies.strategy_cash_etf import CashETFStrategy
    from strategies.strategy_cross_border_etf import CrossBorderETFStrategy
    from strategies.strategy_repo import RepoStrategy

    strat_classes = [CashETFStrategy, CrossBorderETFStrategy, RepoStrategy]
    bt = Backtester(
        cfg=cfg,
        strategy_classes=strat_classes,
        start=start, end=end,
        initial_cash=cfg.get("capital", {}).get("total", 500_000),
    )
    result = bt.run()
    import json
    print("\n=== 回测结果 ===")
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))
    return result


# ── 入口 ───────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="量化交易框架")
    parser.add_argument("--mode",   default="simulation",
                        choices=["live", "simulation", "backtest"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start",  help="回测开始日期 YYYY-MM-DD")
    parser.add_argument("--end",    help="回测结束日期 YYYY-MM-DD")
    parser.add_argument("--api-only", action="store_true")
    parser.add_argument("--port",   type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode:
        cfg["mode"] = args.mode
    if args.port:
        cfg.setdefault("api", {})["port"] = args.port

    # ── 回测模式（不启动 API）──────────────────────────────────
    if args.mode == "backtest":
        from db.database import init_db
        from core.logger import init_logging
        init_logging()
        init_db(cfg.get("database", {}))
        start = args.start or "2024-01-01"
        end   = args.end   or "2024-12-31"
        _run_backtest(cfg, start, end)
        return

    # ── 实盘/仿真 + API ────────────────────────────────────────
    ctx, log = build_context(cfg, args.mode)

    api_cfg   = cfg.get("api", {})
    host      = api_cfg.get("host", "0.0.0.0")
    port      = api_cfg.get("port", 8080)
    token     = api_cfg.get("auth_token", "")
    docs      = api_cfg.get("enable_docs", True)

    from api.app import create_app
    app = create_app(auth_token=token, enable_docs=docs)

    import uvicorn
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    if args.api_only:
        server.run()
        return

    # 并发运行：API + 交易主循环
    async def _main():
        from core.event_bus import get_bus
        get_bus().set_loop(asyncio.get_event_loop())
        await asyncio.gather(
            server.serve(),
            _run_live(ctx, cfg),
        )

    asyncio.run(_main())


if __name__ == "__main__":
    main()
