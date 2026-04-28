# -*- coding: utf-8 -*-
"""
模拟券商 — 仿真/回测专用
记录所有委托，按市价立即成交（乐观假设），支持滑点注入。
"""
import random
import uuid
from datetime import datetime
from typing import Optional

from gateway.broker_api import (
    Balance, BrokerAPI, OrderResult, OrderStatus,
    PositionItem, TradeRecord
)
from core.logger import get_logger

log = get_logger("mock_broker")


class MockBroker(BrokerAPI):
    """
    内存仿真券商。
    - 下单后立即以 price ± slippage 成交
    - 持仓/资金在内存维护
    - 适用于仿真模式和回测
    """

    def __init__(self, initial_cash: float = 500_000.0,
                 slippage_pct: float = 0.0002):
        self._cash         = initial_cash
        self._slippage_pct = slippage_pct
        self._positions: dict[str, PositionItem] = {}
        self._orders: list[OrderStatus]   = []
        self._trades: list[TradeRecord]   = []

    def login(self) -> bool:
        log.info("mock_login_ok", cash=self._cash)
        return True

    def logout(self):
        log.info("mock_logout")

    def get_balance(self) -> Balance:
        mv = sum(p.market_value for p in self._positions.values())
        return Balance(
            cash         = self._cash,
            market_value = mv,
            total_asset  = self._cash + mv,
            available    = self._cash,
        )

    def get_positions(self) -> list[PositionItem]:
        return list(self._positions.values())

    def place_order(self, symbol: str, side: str,
                    price: float, qty: float,
                    order_type: str = "LIMIT") -> OrderResult:
        oid = str(uuid.uuid4())[:12]

        # 注入滑点
        slippage = price * self._slippage_pct * (1 if side == "BUY" else -1)
        fill_price = round(price + slippage * random.uniform(0.5, 1.5), 4)

        amount = fill_price * qty
        fee    = amount * 0.0003   # 模拟万3手续费

        order_stat = OrderStatus(
            broker_order_id = oid,
            symbol  = symbol,
            side    = side,
            price   = price,
            qty     = qty,
            filled_qty = qty,
            status  = "FILLED",
        )
        self._orders.append(order_stat)

        trade = TradeRecord(
            broker_order_id = oid,
            trade_id = f"T{oid}",
            symbol   = symbol,
            side     = side,
            qty      = qty,
            price    = fill_price,
            amount   = amount,
            fee      = fee,
            traded_at = datetime.now(),
        )
        self._trades.append(trade)

        # 更新持仓和资金
        if side.upper() == "BUY":
            self._cash -= (amount + fee)
            pos = self._positions.get(symbol, PositionItem(symbol=symbol, name=symbol))
            new_qty = pos.qty + qty
            pos.cost_price = (pos.cost_price * pos.qty + amount) / new_qty if new_qty else fill_price
            pos.qty           = new_qty
            pos.available_qty = new_qty
            pos.market_price  = fill_price
            pos.market_value  = new_qty * fill_price
            self._positions[symbol] = pos
        else:
            self._cash += (amount - fee)
            if symbol in self._positions:
                pos = self._positions[symbol]
                pos.qty -= qty
                pos.available_qty -= qty
                if pos.qty <= 0:
                    del self._positions[symbol]
                else:
                    pos.market_value = pos.qty * fill_price
                    self._positions[symbol] = pos

        log.info("mock_order_filled", symbol=symbol, side=side,
                 qty=qty, fill_price=fill_price, slippage=slippage)
        return OrderResult(success=True, broker_order_id=oid)

    def cancel_order(self, broker_order_id: str) -> bool:
        for o in self._orders:
            if o.broker_order_id == broker_order_id and o.status == "PENDING":
                o.status = "CANCELLED"
                return True
        return False

    def get_orders(self, date: Optional[str] = None) -> list[OrderStatus]:
        return list(self._orders)

    def get_trades(self, date: Optional[str] = None) -> list[TradeRecord]:
        return list(self._trades)

    def etf_apply(self, etf_code: str, qty: float) -> OrderResult:
        return self.place_order(etf_code, "BUY", 1.0, qty, "APPLY")

    def etf_redeem(self, etf_code: str, qty: float) -> OrderResult:
        return self.place_order(etf_code, "SELL", 1.0, qty, "REDEEM")

    def place_repo(self, symbol: str, rate: float, qty: float) -> OrderResult:
        oid = f"REPO-{uuid.uuid4()}"[:16]
        log.info("mock_repo", symbol=symbol, rate=rate, qty=qty)
        self._trades.append(TradeRecord(
            broker_order_id = oid,
            trade_id = oid,
            symbol   = symbol,
            side     = "REPO",
            qty      = qty,
            price    = rate,
            amount   = qty * 1000,
            fee      = 0.0,
        ))
        return OrderResult(success=True, broker_order_id=oid)

    def update_market_prices(self, prices: dict[str, float]):
        """回测时批量更新行情，重新计算浮盈。"""
        for sym, px in prices.items():
            if sym in self._positions:
                pos = self._positions[sym]
                pos.market_price  = px
                pos.market_value  = pos.qty * px
                pos.unrealized_pnl = (px - pos.cost_price) * pos.qty
