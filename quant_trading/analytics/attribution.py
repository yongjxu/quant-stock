# -*- coding: utf-8 -*-
"""
收益归因模块
将总收益拆分为：
  策略贡献  strategy_attribution[strategy] = pnl
  标的贡献  symbol_attribution[symbol]     = pnl
  来源类型  source_attribution[type]       = pnl
    type: premium_arb / discount_arb / repo / cash_interest / cb_arb
"""
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

from db.database import get_session
from db.models import DailyPnL, Trade
from core.logger import get_logger

log = get_logger("attribution")


class AttributionEngine:

    def get_attribution(self, start: Optional[str] = None,
                        end: Optional[str] = None) -> dict:
        """
        按时间范围计算收益归因。
        返回：{strategy, symbol, source_type, period} 多维拆分
        """
        if start is None:
            start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")

        with get_session() as s:
            rows = s.query(DailyPnL).filter(
                DailyPnL.date >= start,
                DailyPnL.date <= end,
            ).all()

        strategy_pnl: dict[str, float] = defaultdict(float)
        symbol_pnl:   dict[str, float] = defaultdict(float)
        source_pnl:   dict[str, float] = defaultdict(float)
        daily_pnl:    dict[str, float] = defaultdict(float)

        total_pnl = 0.0
        for r in rows:
            pnl = r.realized_pnl - r.fee
            strategy_pnl[r.strategy] += pnl
            symbol_pnl[r.symbol or "cash"]  += pnl
            source_pnl[self._infer_source(r.strategy)] += pnl
            daily_pnl[r.date]         += pnl
            total_pnl += pnl

        return {
            "period":   {"start": start, "end": end},
            "total_pnl": round(total_pnl, 2),
            "by_strategy": {
                k: {
                    "pnl": round(v, 2),
                    "contribution_pct": round(v / total_pnl * 100, 1) if total_pnl else 0
                }
                for k, v in sorted(strategy_pnl.items(), key=lambda x: -x[1])
            },
            "by_symbol": {
                k: round(v, 2)
                for k, v in sorted(symbol_pnl.items(), key=lambda x: -abs(x[1]))
            },
            "by_source": {
                k: round(v, 2)
                for k, v in source_pnl.items()
            },
            "by_date": dict(sorted(daily_pnl.items())),
        }

    def get_trade_attribution(self, date: Optional[str] = None) -> list[dict]:
        """每笔成交的收益归因"""
        date = date or datetime.now().strftime("%Y-%m-%d")
        result = []

        with get_session() as s:
            trades = s.query(Trade).filter(
                Trade.traded_at >= f"{date} 00:00:00",
                Trade.traded_at <= f"{date} 23:59:59",
                Trade.side == "SELL",
            ).all()

            for t in trades:
                # 找到对应的买入价
                buy_trade = s.query(Trade).filter(
                    Trade.order_id == t.order_id,
                    Trade.side == "BUY",
                ).first()
                if not buy_trade:
                    continue

                gross_pnl = t.amount - buy_trade.amount
                net_pnl   = gross_pnl - t.fee - buy_trade.fee
                result.append({
                    "trade_id":    t.trade_id,
                    "strategy":    t.strategy,
                    "symbol":      t.symbol,
                    "buy_price":   round(buy_trade.price, 4),
                    "sell_price":  round(t.price, 4),
                    "qty":         t.qty,
                    "gross_pnl":   round(gross_pnl, 2),
                    "fee":         round(t.fee + buy_trade.fee, 4),
                    "net_pnl":     round(net_pnl, 2),
                    "source":      self._infer_source(t.strategy),
                    "traded_at":   str(t.traded_at),
                })
        return result

    @staticmethod
    def _infer_source(strategy: str) -> str:
        mapping = {
            "cash_etf":          "cash_interest",
            "cross_border_etf":  "premium_arb",
            "cb_arbitrage":      "cb_arb",
            "repo":              "repo",
        }
        return mapping.get(strategy, "other")
