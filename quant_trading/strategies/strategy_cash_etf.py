# -*- coding: utf-8 -*-
"""
策略：场内货币基金套利（511990 华宝现金添益 等）
逻辑：
  节假日前夕买入场内货基，持有至节后首个交易日卖出，
  获取节假日期间（通常3~7天）利息。
  常规日：监控货基折价机会（货基价格<1.000时买入）。

业务规则（硬约束）：
  - 禁止溢价买入（price > 1.000 + 0.01% 不操作）
  - 节假日前才执行大额买入
  - 常规日仅监控折价机会
"""
from datetime import datetime, timedelta
from typing import Optional

from core.event_bus import Event
from core.scheduler import is_trading_time, add_cron_job
from strategies.base_strategy import BaseStrategy, Signal
from data.market_data import Tick


class CashETFStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "cash_etf"

    def init(self):
        symbols = self.cfg.get("symbols", ["511990.SS", "511880.SS"])
        for sym in symbols:
            self.market_data.subscribe(sym)

        # 注册尾盘定时检查（14:55 触发买入检查）
        add_cron_job(self._check_buy, "55 14 * * 1-5", job_id="cash_etf_pre_close")
        # 注册开盘定时检查（09:32 触发卖出检查）
        add_cron_job(self._check_sell, "32 09 * * 1-5", job_id="cash_etf_open")

        self.log.info("cash_etf_init", symbols=symbols)

    # ── 实时 TICK 驱动（折价机会）─────────────────────────────
    def on_tick(self, event: Event):
        tick: Tick = event.data
        if not self._is_target(tick.symbol):
            return

        # 规则：禁止溢价买入
        if tick.price > 1.001:
            return  # 溢价，不操作

        # 折价 > 0.05% 且有可用资金，触发买入信号
        if tick.price < 0.999 and self._available_cash() > 1000:
            discount_pct = (1.0 - tick.price) / 1.0 * 100
            max_cny = min(
                self._max_allowed_cny(),
                self.cfg.get("max_position_cny", 150000)
            )
            if max_cny < 1000:
                return

            qty = int(max_cny / tick.price / 100) * 100   # 取整到100份

            self._emit_signal(Signal(
                strategy    = self.name,
                symbol_buy  = tick.symbol,
                symbol_sell = None,
                action      = "BUY",
                price_buy   = tick.price,
                qty         = qty,
                amount_cny  = qty * tick.price,
                reason      = f"货基折价{discount_pct:.3f}%买入",
            ))

    # ── 定时任务：尾盘前（节假日前夕）买入 ───────────────────
    def _check_buy(self):
        if not is_trading_time():
            return
        if not self._is_pre_holiday_or_month_end():
            return

        symbols  = self.cfg.get("symbols", ["511990.SS"])
        bonus_days = self._holiday_bonus_days()
        if bonus_days < 1:
            return

        for sym in symbols[:2]:
            tick = self.market_data.get_tick(sym)
            if not tick or tick.price <= 0:
                continue
            # 硬约束：不溢价买入
            if tick.price > 1.001:
                self.log.warning("premium_buy_blocked",
                                 symbol=sym, price=tick.price)
                continue

            max_cny = min(self._max_allowed_cny(),
                          self.cfg.get("max_position_cny", 150000))
            if max_cny < 1000:
                continue

            qty = int(max_cny / tick.price / 100) * 100
            if qty <= 0:
                continue

            est_yield = 2.2 / 365 * (1 + bonus_days) * 100
            self._emit_signal(Signal(
                strategy    = self.name,
                symbol_buy  = sym,
                symbol_sell = None,
                action      = "BUY",
                price_buy   = tick.price,
                qty         = qty,
                amount_cny  = qty * tick.price,
                reason      = f"节前/月末买入，计{1+bonus_days}天利息，估收益{est_yield:.3f}%",
                extra       = {"bonus_days": bonus_days},
            ))
            break   # 只买一只

    # ── 定时任务：节后/次日开盘卖出 ──────────────────────────
    def _check_sell(self):
        if not is_trading_time():
            return

        symbols = self.cfg.get("symbols", ["511990.SS"])
        for sym in symbols:
            qty = self._get_position_qty(sym)
            if qty <= 0:
                continue
            tick = self.market_data.get_tick(sym)
            if not tick:
                continue

            # 若昨日是节假日，则今日开盘卖出获利
            # 简化判断：开盘后有持仓即视为需要卖出
            self._emit_signal(Signal(
                strategy    = self.name,
                symbol_buy  = sym,
                symbol_sell = None,
                action      = "SELL",
                price_sell  = tick.price,
                qty         = qty,
                amount_cny  = qty * tick.price,
                reason      = "节后/次日开盘卖出",
            ))

    # ── 工具方法 ──────────────────────────────────────────────
    def _is_target(self, symbol: str) -> bool:
        return symbol in self.cfg.get("symbols", ["511990.SS", "511880.SS"])

    def _is_pre_holiday_or_month_end(self) -> bool:
        today = datetime.now()
        # 月末最后2个交易日
        month_end = (today.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        if (month_end - today).days <= 2:
            return True
        # 简化节假日判断：明天是否非交易日
        tomorrow = today + timedelta(days=1)
        return tomorrow.weekday() >= 4   # 周五/周末前算节前

    def _holiday_bonus_days(self) -> int:
        today = datetime.now()
        check = today + timedelta(days=1)
        extra = 0
        for _ in range(7):
            if check.weekday() < 5:   # 简化：不考虑法定节假日
                break
            extra += 1
            check += timedelta(days=1)
        return extra
