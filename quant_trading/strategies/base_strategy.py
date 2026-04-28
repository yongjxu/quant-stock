# -*- coding: utf-8 -*-
"""
策略基类 — 所有套利策略必须继承此类
统一接口：init / on_tick / on_order / on_trade / on_timer
策略热加载：由 StrategyLoader 负责 importlib 动态导入
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from core.scheduler import is_trading_time


@dataclass
class Signal:
    strategy:   str
    symbol_buy:   str
    symbol_sell:  Optional[str]   # None 表示单腿操作
    action:     str               # BUY_APPLY / BUY / SELL / REDEEM / REPO
    price_buy:  float = 0.0
    price_sell: float = 0.0
    qty:        float = 0.0
    amount_cny: float = 0.0
    reason:     str   = ""
    extra:      dict  = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


class BaseStrategy(ABC):
    """
    套利策略基类。
    子类必须实现：name, init(), on_tick()
    可选覆盖：on_order(), on_trade(), on_timer()
    """

    def __init__(self, cfg: dict, broker, market_data):
        self.cfg         = cfg
        self.broker      = broker
        self.market_data = market_data
        self._enabled    = cfg.get("enabled", True)
        self._params     = dict(cfg)
        self.log         = get_logger(self.name)
        self._bus        = get_bus()

    # ── 子类必须实现 ──────────────────────────────────────────
    @property
    @abstractmethod
    def name(self) -> str:
        """策略唯一名称（snake_case）"""

    @abstractmethod
    def init(self):
        """策略初始化：订阅行情、注册定时器等"""

    @abstractmethod
    def on_tick(self, event: Event):
        """行情驱动。每个 TICK 事件触发一次。"""

    # ── 可选覆盖 ──────────────────────────────────────────────
    def on_order(self, event: Event):
        """订单状态变化回调"""

    def on_trade(self, event: Event):
        """成交回报回调"""

    def on_timer(self, event: Event):
        """定时器回调"""

    # ── 策略控制 ──────────────────────────────────────────────
    def start(self):
        self._enabled = True
        self.init()
        self._bus.on(EventType.TICK,  self.on_tick)
        self._bus.on(EventType.ORDER_ACK,    self.on_order)
        self._bus.on(EventType.TRADE,        self.on_trade)
        self._bus.on(EventType.TIMER,        self.on_timer)
        self.log.info("strategy_started", strategy=self.name)
        self._bus.publish(Event(EventType.STRATEGY_START, data=self.name, source=self.name))

    def stop(self):
        self._enabled = False
        self._bus.off(EventType.TICK,  self.on_tick)
        self._bus.off(EventType.TRADE, self.on_trade)
        self.log.info("strategy_stopped", strategy=self.name)
        self._bus.publish(Event(EventType.STRATEGY_STOP, data=self.name, source=self.name))

    def update_params(self, new_params: dict):
        self._params.update(new_params)
        self.cfg.update(new_params)
        self.log.info("params_updated", new=new_params)

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    # ── 工具方法 ──────────────────────────────────────────────
    def _emit_signal(self, signal: Signal):
        """向执行引擎发出信号"""
        if not self._enabled:
            return
        if not is_trading_time():
            self.log.debug("outside_trading_hours", signal=signal.action)
            return
        self._bus.publish(Event(
            type=EventType.SIGNAL, data=signal, source=self.name
        ))
        self.log.info("signal_emitted",
                      action=signal.action,
                      buy=signal.symbol_buy,
                      qty=signal.qty,
                      reason=signal.reason)

    def _get_price(self, symbol: str) -> Optional[float]:
        return self.market_data.get_price(symbol)

    def _get_position_qty(self, symbol: str) -> float:
        for p in self.broker.get_positions():
            if p.symbol == symbol or symbol.replace(".SS", "").replace(".SZ", "") in p.symbol:
                return p.qty
        return 0.0

    def _available_cash(self) -> float:
        return self.broker.get_balance().available

    def _max_allowed_cny(self) -> float:
        limit = self.cfg.get("max_position_cny", 0)
        current_mv = sum(
            p.market_value for p in self.broker.get_positions()
            if p.strategy == self.name if hasattr(p, "strategy") else True
        )
        return max(0.0, limit - current_mv)
