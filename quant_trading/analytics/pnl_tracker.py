# -*- coding: utf-8 -*-
"""
损益追踪器
- 订阅 TRADE 事件，实时累计每日/每策略/每标的收益
- 提供查询接口：当日/本周/本月/累计
- 计算资金利用率、年化收益率、最大回撤、胜率
"""
import json
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from db.database import get_session
from db.models import CapitalFlow, DailyPnL, Trade

log = get_logger("pnl_tracker")


class PnLTracker:
    def __init__(self, broker, capital_total: float):
        self._broker        = broker
        self._capital_total = capital_total
        self._daily: dict[str, dict] = defaultdict(lambda: {
            "realized": 0.0, "fee": 0.0, "turnover": 0.0, "trades": 0
        })
        self._cum_pnl     = 0.0
        self._peak_asset  = capital_total
        self._max_dd      = 0.0
        self._wins        = 0
        self._total_trades = 0
        get_bus().on(EventType.TRADE, self._on_trade, priority=20)

    # ── 事件驱动累计 ──────────────────────────────────────────
    def _on_trade(self, event: Event):
        data = event.data
        if not isinstance(data, dict):
            return

        strategy  = data.get("strategy", "unknown")
        symbol    = data.get("symbol", "")
        side      = data.get("side", "BUY")
        qty       = data.get("qty", 0.0)
        fill_px   = data.get("fill_price", 0.0)
        target_px = data.get("target_price", fill_px)
        fee       = qty * fill_px * 0.0003
        amount    = qty * fill_px
        date_str  = datetime.now().strftime("%Y-%m-%d")
        key       = f"{date_str}:{strategy}:{symbol}"

        self._daily[key]["turnover"] += amount
        self._daily[key]["fee"]      += fee
        self._daily[key]["trades"]   += 1

        if side == "SELL":
            cost = qty * target_px
            pnl  = amount - cost - fee
            self._daily[key]["realized"] += pnl
            self._cum_pnl += pnl
            if pnl > 0:
                self._wins += 1
            self._total_trades += 1

        # 更新资金曲线
        asset = self._broker.get_balance().total_asset
        if asset > self._peak_asset:
            self._peak_asset = asset
        dd = (self._peak_asset - asset) / self._peak_asset if self._peak_asset else 0
        if dd > self._max_dd:
            self._max_dd = dd

        self._save_daily_snapshot(date_str, strategy, symbol, key, fee)
        self._save_capital_flow(asset)

        get_bus().publish(Event(EventType.PNL_UPDATE,
                                data=self.get_summary(), source="pnl_tracker"))

    # ── 查询接口 ──────────────────────────────────────────────
    def get_summary(self) -> dict:
        balance = self._broker.get_balance()
        asset   = balance.total_asset
        cost    = self._capital_total

        trading_days = self._count_trading_days_from_start()
        annual_ret   = (self._cum_pnl / cost) / max(trading_days, 1) * 250 if cost else 0

        return {
            "total_asset":    round(asset, 2),
            "cash":           round(balance.cash, 2),
            "market_value":   round(balance.market_value, 2),
            "cum_pnl":        round(self._cum_pnl, 2),
            "cum_pnl_pct":    round(self._cum_pnl / cost * 100, 3) if cost else 0,
            "annual_return_pct": round(annual_ret * 100, 2),
            "max_drawdown_pct":  round(self._max_dd * 100, 3),
            "win_rate_pct":   round(self._wins / max(self._total_trades, 1) * 100, 1),
            "total_trades":   self._total_trades,
            "capital_utilization": round(balance.market_value / asset * 100, 1) if asset else 0,
            "updated_at":     datetime.now().isoformat(),
        }

    def get_daily_pnl(self, date: Optional[str] = None) -> list[dict]:
        date = date or datetime.now().strftime("%Y-%m-%d")
        result = []
        with get_session() as s:
            rows = s.query(DailyPnL).filter(DailyPnL.date == date).all()
            for r in rows:
                result.append({
                    "date":         r.date,
                    "strategy":     r.strategy,
                    "symbol":       r.symbol,
                    "realized_pnl": r.realized_pnl,
                    "fee":          r.fee,
                    "turnover":     r.turnover,
                    "trade_count":  r.trade_count,
                    "capital_util": r.capital_util,
                })
        return result

    def get_strategy_breakdown(self, days: int = 30) -> list[dict]:
        """按策略汇总最近N天收益"""
        start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        result: dict[str, dict] = defaultdict(lambda: {
            "pnl": 0.0, "fee": 0.0, "turnover": 0.0, "trades": 0
        })
        with get_session() as s:
            rows = s.query(DailyPnL).filter(DailyPnL.date >= start).all()
            for r in rows:
                result[r.strategy]["pnl"]      += r.realized_pnl
                result[r.strategy]["fee"]      += r.fee
                result[r.strategy]["turnover"] += r.turnover
                result[r.strategy]["trades"]   += r.trade_count

        return [{"strategy": k, **v} for k, v in result.items()]

    def get_period_pnl(self, period: str = "month") -> dict:
        """period: day / week / month / all"""
        if period == "day":
            start = datetime.now().strftime("%Y-%m-%d")
        elif period == "week":
            start = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        elif period == "month":
            start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        else:
            start = "2000-01-01"

        with get_session() as s:
            rows = s.query(DailyPnL).filter(DailyPnL.date >= start).all()
            pnl     = sum(r.realized_pnl for r in rows)
            fee     = sum(r.fee for r in rows)
            trades  = sum(r.trade_count for r in rows)
            turnover = sum(r.turnover for r in rows)

        return {
            "period":   period,
            "pnl":      round(pnl, 2),
            "fee":      round(fee, 2),
            "turnover": round(turnover, 2),
            "trades":   trades,
            "net_pnl":  round(pnl - fee, 2),
        }

    # ── 持久化 ────────────────────────────────────────────────
    def _save_daily_snapshot(self, date_str, strategy, symbol, key, fee):
        info = self._daily[key]
        balance = self._broker.get_balance()
        util = balance.market_value / balance.total_asset if balance.total_asset else 0

        with get_session() as s:
            existing = s.query(DailyPnL).filter_by(
                date=date_str, strategy=strategy, symbol=symbol
            ).first()
            if existing:
                existing.realized_pnl = round(info["realized"], 4)
                existing.fee          = round(info["fee"], 4)
                existing.turnover     = round(info["turnover"], 2)
                existing.trade_count  = info["trades"]
                existing.capital_util = round(util, 4)
            else:
                s.add(DailyPnL(
                    date         = date_str,
                    strategy     = strategy,
                    symbol       = symbol,
                    realized_pnl = round(info["realized"], 4),
                    fee          = round(info["fee"], 4),
                    turnover     = round(info["turnover"], 2),
                    trade_count  = info["trades"],
                    capital_util = round(util, 4),
                ))

    def _save_capital_flow(self, asset: float):
        balance = self._broker.get_balance()
        with get_session() as s:
            s.add(CapitalFlow(
                total_asset  = round(asset, 2),
                cash         = round(balance.cash, 2),
                market_value = round(balance.market_value, 2),
                daily_pnl    = 0.0,
                cum_pnl      = round(self._cum_pnl, 2),
                drawdown     = round(self._max_dd * 100, 3),
            ))

    def _count_trading_days_from_start(self) -> int:
        with get_session() as s:
            count = s.query(DailyPnL.date).distinct().count()
        return max(count, 1)
