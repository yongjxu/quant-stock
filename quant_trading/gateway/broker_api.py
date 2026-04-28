# -*- coding: utf-8 -*-
"""
统一交易接口抽象层
所有券商适配器必须实现此接口，策略层只调用 BrokerAPI。
替换券商：实例化不同的子类，注入到 ExecutionEngine 即可。
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Balance:
    cash:          float = 0.0
    market_value:  float = 0.0
    total_asset:   float = 0.0
    available:     float = 0.0    # 可用资金
    frozen:        float = 0.0    # 冻结资金


@dataclass
class PositionItem:
    symbol:         str  = ""
    name:           str  = ""
    qty:            float = 0.0
    available_qty:  float = 0.0   # 可卖数量
    cost_price:     float = 0.0
    market_price:   float = 0.0
    market_value:   float = 0.0
    unrealized_pnl: float = 0.0


@dataclass
class OrderResult:
    success:        bool = False
    broker_order_id: str = ""
    error_msg:      str  = ""


@dataclass
class TradeRecord:
    broker_order_id: str = ""
    trade_id:       str  = ""
    symbol:         str  = ""
    side:           str  = ""    # BUY / SELL
    qty:            float = 0.0
    price:          float = 0.0
    amount:         float = 0.0
    fee:            float = 0.0
    traded_at:      datetime = field(default_factory=datetime.now)


@dataclass
class OrderStatus:
    broker_order_id: str  = ""
    symbol:         str   = ""
    side:           str   = ""
    price:          float = 0.0
    qty:            float = 0.0
    filled_qty:     float = 0.0
    status:         str   = ""   # 未报/已报/部成/已成/已撤/废单
    cancel_qty:     float = 0.0


class BrokerAPI(ABC):
    """
    统一交易接口。所有方法均为同步调用（线程池内执行）。
    实现类需处理：超时、重试、登录保活。
    """

    # ── 账户管理 ──────────────────────────────────────────────
    @abstractmethod
    def login(self) -> bool:
        """登录。返回是否成功。"""

    @abstractmethod
    def logout(self):
        """登出，释放资源。"""

    @abstractmethod
    def get_balance(self) -> Balance:
        """查询资金账户。"""

    @abstractmethod
    def get_positions(self) -> list[PositionItem]:
        """查询全部持仓。"""

    # ── 委托管理 ──────────────────────────────────────────────
    @abstractmethod
    def place_order(self, symbol: str, side: str,
                    price: float, qty: float,
                    order_type: str = "LIMIT") -> OrderResult:
        """
        普通股票/ETF下单。
        side: BUY / SELL
        order_type: LIMIT / MARKET
        """

    @abstractmethod
    def cancel_order(self, broker_order_id: str) -> bool:
        """撤单。返回是否成功。"""

    @abstractmethod
    def get_orders(self, date: Optional[str] = None) -> list[OrderStatus]:
        """查询当日委托列表。"""

    @abstractmethod
    def get_trades(self, date: Optional[str] = None) -> list[TradeRecord]:
        """查询当日成交列表。"""

    # ── ETF 申赎 ──────────────────────────────────────────────
    @abstractmethod
    def etf_apply(self, etf_code: str, qty: float) -> OrderResult:
        """
        ETF 申购（按份额，最小申购单位通常为 1000份/手）。
        qty: 申购份数
        """

    @abstractmethod
    def etf_redeem(self, etf_code: str, qty: float) -> OrderResult:
        """ETF 赎回。"""

    # ── 逆回购 ────────────────────────────────────────────────
    @abstractmethod
    def place_repo(self, symbol: str, rate: float, qty: float) -> OrderResult:
        """
        国债逆回购。
        symbol: 204001（GC001）/ 131810（R-001）
        rate:   年化利率（%）
        qty:    交易金额 / 1000（手），最小 1 手 = 1000 元
        """

    # ── 工具方法（默认实现，子类可覆盖）─────────────────────────
    def is_connected(self) -> bool:
        try:
            self.get_balance()
            return True
        except Exception:
            return False

    @property
    def name(self) -> str:
        return self.__class__.__name__
