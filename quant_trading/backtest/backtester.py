# -*- coding: utf-8 -*-
"""
策略回测引擎
- 读取历史行情（yfinance / CSV）
- 逐日回放 TICK 事件
- 用 MockBroker 执行交易
- 输出绩效报告
"""
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from data.market_data import Tick
from gateway.mock_broker import MockBroker

log = get_logger("backtester")


class BacktestResult:
    def __init__(self):
        self.daily_equity: list[dict] = []
        self.trades:       list[dict] = []
        self.total_pnl    = 0.0
        self.max_drawdown = 0.0
        self.win_rate     = 0.0
        self.annual_return = 0.0
        self.sharpe        = 0.0

    def summary(self) -> dict:
        return {
            "total_pnl":     round(self.total_pnl, 2),
            "max_drawdown":  round(self.max_drawdown * 100, 3),
            "win_rate":      round(self.win_rate * 100, 1),
            "annual_return": round(self.annual_return * 100, 2),
            "sharpe":        round(self.sharpe, 3),
            "trade_count":   len(self.trades),
        }


class Backtester:
    def __init__(self, cfg: dict, strategy_classes: list,
                 start: str, end: str, initial_cash: float = 500_000):
        self._cfg       = cfg
        self._strat_cls = strategy_classes
        self._start     = start
        self._end       = end
        self._cash      = initial_cash
        self._broker    = MockBroker(initial_cash=initial_cash)

    def run(self) -> BacktestResult:
        from data.market_data import MarketDataManager
        from execution.order_manager import OrderManager
        from risk.risk_manager import RiskManager
        from execution.execution_engine import ExecutionEngine

        # 搭建环境
        market_data = MarketDataManager(interval=999999)  # 不自动轮询
        risk        = RiskManager(self._cfg, self._broker, market_data)
        om          = OrderManager(self._broker, cancel_timeout=0)
        engine      = ExecutionEngine(om, risk)
        engine.start()

        # 实例化策略
        strategies = {}
        for cls in self._strat_cls:
            strat_cfg = self._cfg.get("strategies", {}).get(
                cls.__name__.replace("Strategy","").lower(), {}
            )
            strat = cls(strat_cfg, self._broker, market_data)
            strat.start()
            strategies[strat.name] = strat

        # 获取标的列表
        symbols = self._collect_symbols(strategies)
        log.info("backtest_start", start=self._start, end=self._end,
                 symbols=symbols, cash=self._cash)

        # 拉取历史行情
        histories = self._load_history(symbols)

        # 逐日回放
        result    = BacktestResult()
        equity    = self._cash
        peak      = self._cash

        start_dt = pd.to_datetime(self._start)
        end_dt   = pd.to_datetime(self._end)
        dates    = pd.bdate_range(start_dt, end_dt)

        for date in dates:
            date_str = date.strftime("%Y-%m-%d")
            prices = {}
            for sym, hist in histories.items():
                if date_str in hist.index.strftime("%Y-%m-%d"):
                    row = hist.loc[hist.index.strftime("%Y-%m-%d") == date_str].iloc[0]
                    prices[sym] = float(row.get("Close", row.get("close", 0)))

            if not prices:
                continue

            self._broker.update_market_prices(prices)
            market_data._last_ticks.clear()
            for sym, px in prices.items():
                if px <= 0:
                    continue
                tick = Tick(symbol=sym, name=sym, price=px,
                            prev_close=px, open=px, high=px,
                            low=px, volume=0, amount=0)
                market_data._last_ticks[sym] = tick
                get_bus().publish(Event(
                    type=EventType.TICK, data=tick, source="backtester"
                ))

            # 每日收盘更新净值
            balance = self._broker.get_balance()
            equity  = balance.total_asset
            peak    = max(peak, equity)
            dd      = (peak - equity) / peak if peak else 0
            result.max_drawdown = max(result.max_drawdown, dd)
            result.daily_equity.append({
                "date": date_str, "equity": round(equity, 2), "drawdown": round(dd * 100, 3)
            })

        # 统计
        result.trades  = self._broker._trades
        result.total_pnl = equity - self._cash
        wins   = sum(1 for t in self._broker._trades if t.side == "SELL" and t.amount > 0)
        sells  = sum(1 for t in self._broker._trades if t.side == "SELL")
        result.win_rate = wins / max(sells, 1)

        days = len(dates)
        if days > 1 and self._cash > 0:
            total_ret = result.total_pnl / self._cash
            result.annual_return = (1 + total_ret) ** (250 / days) - 1

            if result.daily_equity:
                equity_series = pd.Series([d["equity"] for d in result.daily_equity])
                daily_ret = equity_series.pct_change().dropna()
                if daily_ret.std() > 0:
                    result.sharpe = (daily_ret.mean() / daily_ret.std()) * (250 ** 0.5)

        log.info("backtest_done", **result.summary())
        return result

    def _collect_symbols(self, strategies: dict) -> list[str]:
        symbols = set()
        for strat in strategies.values():
            syms = strat.cfg.get("symbols", [])
            if isinstance(syms, list):
                symbols.update(syms)
            targets = strat.cfg.get("targets", [])
            for t in targets:
                if "etf_code" in t:
                    symbols.add(t["etf_code"])
        return list(symbols)

    def _load_history(self, symbols: list[str]) -> dict[str, pd.DataFrame]:
        result = {}
        for sym in symbols:
            try:
                import yfinance as yf
                hist = yf.Ticker(sym).history(
                    start=self._start, end=self._end
                )
                if not hist.empty:
                    result[sym] = hist
                    log.debug("history_loaded", symbol=sym, rows=len(hist))
            except Exception as e:
                log.warning("history_load_fail", symbol=sym, error=str(e))
        return result
