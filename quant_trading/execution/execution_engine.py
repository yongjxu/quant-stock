# -*- coding: utf-8 -*-
"""
执行引擎：连接策略信号、风控、订单管理
订阅 SIGNAL 事件 → 风控校验 → OrderManager 提交
"""
from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from execution.order_manager import OrderManager
from risk.risk_manager import RiskManager
from strategies.base_strategy import Signal

log = get_logger("execution_engine")


class ExecutionEngine:
    def __init__(self, order_manager: OrderManager, risk_manager: RiskManager):
        self._om   = order_manager
        self._rm   = risk_manager
        self._bus  = get_bus()

    def start(self):
        self._om.start()
        self._bus.on(EventType.SIGNAL, self._on_signal, priority=10)
        log.info("execution_engine_started")

    def stop(self):
        self._bus.off(EventType.SIGNAL, self._on_signal)

    def _on_signal(self, event: Event):
        signal: Signal = event.data

        # 风控检查
        ok, reason = self._rm.check(signal)
        if not ok:
            log.warning("signal_blocked_by_risk",
                        strategy=signal.strategy,
                        symbol=signal.symbol_buy,
                        reason=reason)
            self._bus.publish(Event(
                type=EventType.RISK_BLOCK,
                data={"signal": signal, "reason": reason},
                source="execution_engine",
            ))
            return

        # 提交订单
        local_oid = self._om.submit(signal)
        if not local_oid:
            log.error("submit_failed", strategy=signal.strategy, symbol=signal.symbol_buy)
