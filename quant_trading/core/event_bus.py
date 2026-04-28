# -*- coding: utf-8 -*-
"""
事件总线 — 模块间解耦通信
支持同步/异步订阅、优先级、一次性订阅
事件类型常量集中在 EventType 中
"""
import asyncio
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional


class EventType(str, Enum):
    # 行情事件
    TICK          = "TICK"           # 实时报价
    IOPV_UPDATE   = "IOPV_UPDATE"    # ETF 净值更新
    # 信号事件
    SIGNAL        = "SIGNAL"         # 策略产生套利信号
    SIGNAL_CANCEL = "SIGNAL_CANCEL"  # 信号撤销
    # 订单事件
    ORDER_SUBMIT  = "ORDER_SUBMIT"   # 提交下单
    ORDER_ACK     = "ORDER_ACK"      # 交易所确认
    ORDER_CANCEL  = "ORDER_CANCEL"   # 撤单请求
    ORDER_CANCEL_OK = "ORDER_CANCEL_OK"
    ORDER_REJECT  = "ORDER_REJECT"   # 拒绝
    # 成交事件
    TRADE         = "TRADE"          # 成交回报
    # 风控事件
    RISK_BLOCK    = "RISK_BLOCK"     # 风控拦截
    CIRCUIT_BREAK = "CIRCUIT_BREAK"  # 熔断
    # 系统事件
    TIMER         = "TIMER"          # 定时器
    SESSION_OPEN  = "SESSION_OPEN"   # 开盘
    SESSION_CLOSE = "SESSION_CLOSE"  # 收盘
    STRATEGY_START = "STRATEGY_START"
    STRATEGY_STOP  = "STRATEGY_STOP"
    # 分析事件
    PNL_UPDATE    = "PNL_UPDATE"
    LOSS_RECORD   = "LOSS_RECORD"


@dataclass
class Event:
    type: EventType
    data: Any = None
    source: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    id: str = field(default_factory=lambda: f"{datetime.now().timestamp():.6f}")


class EventBus:
    """
    线程安全的同步+异步事件总线。
    同步订阅：on(type, callback)
    异步订阅：on_async(type, async_callback)
    发布：publish(Event) 或 publish_sync(Event)
    """

    def __init__(self):
        self._sync_handlers:  dict[EventType, list[tuple[int, Callable]]] = defaultdict(list)
        self._async_handlers: dict[EventType, list[tuple[int, Callable]]] = defaultdict(list)
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    # ── 注册 ──────────────────────────────────────────────────────
    def on(self, event_type: EventType, handler: Callable,
           priority: int = 50, once: bool = False):
        """注册同步处理器。priority 越小越先执行。"""
        if once:
            original = handler
            def _once_wrapper(evt):
                self.off(event_type, _once_wrapper)
                original(evt)
            handler = _once_wrapper

        with self._lock:
            self._sync_handlers[event_type].append((priority, handler))
            self._sync_handlers[event_type].sort(key=lambda x: x[0])

    def on_async(self, event_type: EventType, handler: Callable,
                 priority: int = 50):
        """注册异步处理器。"""
        with self._lock:
            self._async_handlers[event_type].append((priority, handler))
            self._async_handlers[event_type].sort(key=lambda x: x[0])

    def off(self, event_type: EventType, handler: Callable):
        """取消注册。"""
        with self._lock:
            self._sync_handlers[event_type] = [
                (p, h) for p, h in self._sync_handlers[event_type] if h is not handler
            ]

    # ── 发布 ──────────────────────────────────────────────────────
    def publish(self, event: Event):
        """同步发布，按优先级依次调用所有同步处理器。"""
        handlers = list(self._sync_handlers.get(event.type, []))
        for _, handler in handlers:
            try:
                handler(event)
            except Exception as e:
                from core.logger import get_logger
                get_logger("event_bus").error(
                    "handler_error", event_type=event.type, handler=handler.__name__, error=str(e)
                )

        # 若有事件循环，调度异步处理器
        if self._loop and self._loop.is_running():
            async_handlers = list(self._async_handlers.get(event.type, []))
            for _, handler in async_handlers:
                asyncio.run_coroutine_threadsafe(
                    self._safe_async_call(handler, event), self._loop
                )

    async def publish_async(self, event: Event):
        """异步发布，同时调用同步+异步处理器。"""
        self.publish(event)
        async_handlers = list(self._async_handlers.get(event.type, []))
        for _, handler in async_handlers:
            await self._safe_async_call(handler, event)

    @staticmethod
    async def _safe_async_call(handler, event: Event):
        try:
            await handler(event)
        except Exception as e:
            from core.logger import get_logger
            get_logger("event_bus").error(
                "async_handler_error", handler=handler.__name__, error=str(e)
            )


# 全局单例
_bus: Optional[EventBus] = None


def get_bus() -> EventBus:
    global _bus
    if _bus is None:
        _bus = EventBus()
    return _bus
