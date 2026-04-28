# -*- coding: utf-8 -*-
"""
风险管理模块（硬约束，不可绕过）
所有规则返回 (True, "") 或 (False, reason)
规则（任意一条触发即拦截）：
  1. 单日最大亏损 max_daily_loss_pct
  2. 单策略最大仓位 strategy_limits
  3. 禁止溢价买入货基/ETF（no_premium_buy）
  4. 盘前/盘后禁止下单（时间窗口）
  5. 异常价格熔断（circuit_breaker_pct）
  6. 单日最大回撤 max_drawdown_pct
"""
from datetime import datetime, time
from typing import Tuple

from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from strategies.base_strategy import Signal

log = get_logger("risk_manager")


class RiskManager:
    def __init__(self, cfg: dict, broker, market_data):
        self._cfg         = cfg
        self._broker      = broker
        self._market_data = market_data
        self._daily_pnl   = 0.0    # 当日已实现损益（负=亏损）
        self._peak_asset  = None   # 净值最高点
        self._halted      = False  # 熔断暂停标志

        get_bus().on(EventType.TRADE, self._on_trade, priority=1)
        get_bus().on(EventType.CIRCUIT_BREAK, self._on_circuit_break, priority=1)

    # ── 总入口 ────────────────────────────────────────────────
    def check(self, signal: Signal) -> Tuple[bool, str]:
        if self._halted:
            return False, "熔断暂停中，所有交易已停止"

        checks = [
            self._check_trading_hours,
            self._check_daily_loss,
            self._check_drawdown,
            self._check_position_limit,
            self._check_no_premium_buy,
            self._check_circuit_breaker,
        ]
        for fn in checks:
            ok, reason = fn(signal)
            if not ok:
                return False, reason
        return True, ""

    # ── 规则1：交易时间 ───────────────────────────────────────
    def _check_trading_hours(self, signal: Signal) -> Tuple[bool, str]:
        risk = self._cfg.get("risk", {})
        now  = datetime.now()

        if now.weekday() >= 5:
            return False, "非交易日"

        t    = now.time()
        pre  = self._parse_time(risk.get("pre_market_stop",  "09:20"))
        post = self._parse_time(risk.get("post_market_stop", "14:58"))

        # 逆回购有专属截止时间
        if signal.action == "REPO":
            repo_dl = self._parse_time(risk.get("repo_deadline", "14:58"))
            if t > repo_dl:
                return False, f"逆回购截止时间 {repo_dl} 已过"
            return True, ""

        # 普通交易时间
        if t < pre:
            return False, f"盘前 {pre} 前不开单"
        if t > post and not (time(13, 0) <= t <= time(15, 0)):
            return False, f"盘后 {post} 后不开单"
        if time(11, 30) < t < time(13, 0):
            return False, "午休时段（11:30~13:00）不开单"

        return True, ""

    # ── 规则2：单日最大亏损 ───────────────────────────────────
    def _check_daily_loss(self, signal: Signal) -> Tuple[bool, str]:
        risk       = self._cfg.get("risk", {})
        max_loss   = risk.get("max_daily_loss_pct", 0.005)
        total_asset = self._broker.get_balance().total_asset
        threshold   = total_asset * max_loss

        if self._daily_pnl < -threshold:
            return False, f"当日已亏损 {abs(self._daily_pnl):.0f}元，超过限制 {threshold:.0f}元"
        return True, ""

    # ── 规则3：最大回撤 ───────────────────────────────────────
    def _check_drawdown(self, signal: Signal) -> Tuple[bool, str]:
        risk    = self._cfg.get("risk", {})
        max_dd  = risk.get("max_drawdown_pct", 0.02)
        balance = self._broker.get_balance()
        asset   = balance.total_asset

        if self._peak_asset is None:
            self._peak_asset = asset
        else:
            self._peak_asset = max(self._peak_asset, asset)

        dd = (self._peak_asset - asset) / self._peak_asset if self._peak_asset else 0
        if dd > max_dd:
            return False, f"回撤 {dd*100:.2f}% 超过限制 {max_dd*100:.1f}%"
        return True, ""

    # ── 规则4：单策略仓位上限 ─────────────────────────────────
    def _check_position_limit(self, signal: Signal) -> Tuple[bool, str]:
        limits   = self._cfg.get("capital", {}).get("strategy_limits", {})
        max_pct  = limits.get(signal.strategy, 0.5)
        total    = self._broker.get_balance().total_asset
        max_cny  = total * max_pct

        # 当前该策略市值（简化：查看标的持仓）
        positions = self._broker.get_positions()
        current   = sum(p.market_value for p in positions
                        if signal.symbol_buy in (p.symbol, p.symbol.replace(".SS","").replace(".SZ","")))

        if current + signal.amount_cny > max_cny:
            return False, (
                f"策略 {signal.strategy} 仓位 {current+signal.amount_cny:.0f}元 "
                f"超限 {max_cny:.0f}元（{max_pct*100:.0f}%）"
            )
        return True, ""

    # ── 规则5：禁止溢价买入货基/ETF ──────────────────────────
    def _check_no_premium_buy(self, signal: Signal) -> Tuple[bool, str]:
        if not self._cfg.get("risk", {}).get("no_premium_buy", True):
            return True, ""
        if signal.action not in ("BUY",):
            return True, ""

        # 货基：场内价不得超过 1.000（允许 0.1% 误差）
        sym = signal.symbol_buy
        if any(sym.startswith(p) for p in ("511990", "511880", "159001", "511850")):
            price = self._market_data.get_price(sym)
            if price and price > 1.001:
                return False, f"货基 {sym} 溢价 {price:.4f} > 1.001，禁止买入"

        # ETF 折溢价：premium_pct > 0 时为溢价，禁止申购
        tick = self._market_data.get_tick(sym)
        if tick and tick.premium_pct is not None and tick.premium_pct > 1.0:
            if signal.action == "BUY":  # 不是申购套利，是普通买入
                return False, f"ETF {sym} 溢价 {tick.premium_pct:.2f}%，禁止溢价买入"

        return True, ""

    # ── 规则6：异常价格熔断 ───────────────────────────────────
    def _check_circuit_breaker(self, signal: Signal) -> Tuple[bool, str]:
        cb_pct = self._cfg.get("risk", {}).get("circuit_breaker_pct", 0.05)
        tick   = self._market_data.get_tick(signal.symbol_buy)
        if tick and abs(tick.change_pct) >= cb_pct * 100:
            # 触发熔断事件
            get_bus().publish(Event(
                type=EventType.CIRCUIT_BREAK,
                data={"symbol": signal.symbol_buy, "change_pct": tick.change_pct},
                source="risk_manager",
            ))
            return False, f"{signal.symbol_buy} 单日涨跌幅 {tick.change_pct:.1f}% 超过熔断阈值"
        return True, ""

    # ── 事件回调 ──────────────────────────────────────────────
    def _on_trade(self, event: Event):
        data = event.data
        if isinstance(data, dict):
            side   = data.get("side", "BUY")
            amount = data.get("qty", 0) * data.get("fill_price", 0)
            fee    = amount * 0.0003
            if side == "SELL":
                cost = data.get("qty", 0) * data.get("target_price", 0)
                self._daily_pnl += amount - cost - fee
            else:
                self._daily_pnl -= fee

    def _on_circuit_break(self, event: Event):
        log.warning("circuit_break_triggered",
                    symbol=event.data.get("symbol"),
                    change_pct=event.data.get("change_pct"))
        self._halted = True

    def reset_daily(self):
        """每日开盘时重置当日统计"""
        self._daily_pnl = 0.0
        self._halted    = False
        log.info("risk_daily_reset")

    def resume(self):
        """手动解除熔断"""
        self._halted = False
        log.info("risk_resumed")

    @staticmethod
    def _parse_time(t_str: str) -> time:
        h, m = map(int, t_str.split(":"))
        return time(h, m)
