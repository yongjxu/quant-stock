# -*- coding: utf-8 -*-
"""
行情管理器：统一行情订阅、IOPV 计算、折溢价计算
定期轮询行情，通过事件总线广播 TICK 事件
"""
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from data.data_source import get_quotes_batch, fetch_iopv

log = get_logger("market_data")


@dataclass
class Tick:
    symbol:     str
    name:       str
    price:      float
    prev_close: float
    open:       float
    high:       float
    low:        float
    volume:     float
    amount:     float
    iopv:       Optional[float] = None       # ETF 指示净值
    premium_pct: Optional[float] = None     # 折溢价率（%）
    change_pct: float = 0.0
    timestamp:  datetime = field(default_factory=datetime.now)


class MarketDataManager:
    """
    行情管理器（单例模式）
    - 维护订阅列表
    - 定期轮询行情，推送 TICK 事件
    - 支持 ETF IOPV 计算 & 折溢价计算
    """

    def __init__(self, interval: int = 3, iopv_interval: int = 10):
        self._subscriptions: set[str] = set()
        self._iopv_codes:    set[str] = set()   # 需要计算IOPV的ETF
        self._last_ticks: dict[str, Tick] = {}
        self._interval   = interval
        self._iopv_interval = iopv_interval
        self._timer: Optional[threading.Timer] = None
        self._running = False
        self._lock    = threading.Lock()

    def subscribe(self, *symbols: str):
        with self._lock:
            for s in symbols:
                self._subscriptions.add(s)

    def subscribe_iopv(self, *etf_codes: str):
        """标记需要实时 IOPV 计算的 ETF"""
        with self._lock:
            for c in etf_codes:
                self._subscriptions.add(c)
                self._iopv_codes.add(c)

    def get_tick(self, symbol: str) -> Optional[Tick]:
        return self._last_ticks.get(symbol)

    def get_price(self, symbol: str) -> Optional[float]:
        t = self._last_ticks.get(symbol)
        return t.price if t else None

    def get_premium_pct(self, etf_code: str) -> Optional[float]:
        """返回 ETF 折溢价率（%）：正=溢价，负=折价"""
        t = self._last_ticks.get(etf_code)
        return t.premium_pct if t else None

    def start(self):
        self._running = True
        self._poll()
        log.info("market_data_started", interval=self._interval)

    def stop(self):
        self._running = False
        if self._timer:
            self._timer.cancel()
        log.info("market_data_stopped")

    # ── 内部轮询 ──────────────────────────────────────────────
    def _poll(self):
        if not self._running:
            return
        try:
            with self._lock:
                symbols = list(self._subscriptions)

            if symbols:
                quotes = get_quotes_batch(symbols)
                for sym, q in quotes.items():
                    tick = self._build_tick(sym, q)
                    self._last_ticks[sym] = tick
                    get_bus().publish(Event(
                        type=EventType.TICK,
                        data=tick,
                        source="market_data",
                    ))
        except Exception as e:
            log.error("poll_error", error=str(e))

        if self._running:
            self._timer = threading.Timer(self._interval, self._poll)
            self._timer.daemon = True
            self._timer.start()

    def _build_tick(self, symbol: str, q: dict) -> Tick:
        price      = q.get("price", 0.0)
        prev_close = q.get("prev_close", 0.0)
        chg_pct    = (price / prev_close - 1) * 100 if prev_close else 0.0

        iopv = None
        premium = None
        if symbol in self._iopv_codes:
            iopv = fetch_iopv(symbol)
            if iopv and iopv > 0 and price > 0:
                premium = (price / iopv - 1) * 100

        return Tick(
            symbol      = symbol,
            name        = q.get("name", symbol),
            price       = price,
            prev_close  = prev_close,
            open        = q.get("open", 0.0),
            high        = q.get("high", 0.0),
            low         = q.get("low", 0.0),
            volume      = q.get("volume", 0.0),
            amount      = q.get("amount", 0.0),
            iopv        = iopv,
            premium_pct = premium,
            change_pct  = round(chg_pct, 3),
        )


_mgr: Optional[MarketDataManager] = None


def get_market_data(interval: int = 3) -> MarketDataManager:
    global _mgr
    if _mgr is None:
        _mgr = MarketDataManager(interval=interval)
    return _mgr
