# -*- coding: utf-8 -*-
"""
策略：跨境 ETF 折溢价套利（QDII）
标的：纳指ETF(159632) / 恒生科技ETF(513130) / 日经ETF(513520)
逻辑：
  场内价 > IOPV × (1 + premium_thr) → 申购套利（买入一篮子→场内卖ETF）
  场内价 < IOPV × (1 - discount_thr) → 赎回套利（场内买ETF→赎回成分股卖出）

注意：
  - QDII ETF 受外汇额度限制，申购可能限制，需实时验证
  - IOPV = 境外指数 × 汇率 × 调整系数，日内估算存在误差
  - 套利窗口通常在开盘后汇率/指数定价不同步时出现
"""
from core.event_bus import Event, EventType
from data.market_data import Tick
from strategies.base_strategy import BaseStrategy, Signal


class CrossBorderETFStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "cross_border_etf"

    def init(self):
        targets = self.cfg.get("targets", [])
        for t in targets:
            self.market_data.subscribe_iopv(t["etf_code"])   # 订阅+IOPV
        self.log.info("cross_border_etf_init",
                      etfs=[t["etf_code"] for t in targets])

    def on_tick(self, event: Event):
        tick: Tick = event.data
        target = self._find_target(tick.symbol)
        if not target:
            return
        if tick.price <= 0:
            return

        # IOPV 优先用实时接口，失败则用上一日净值估算
        iopv = tick.iopv or self._estimate_iopv(target)
        if not iopv or iopv <= 0:
            self.log.debug("iopv_unavailable", symbol=tick.symbol)
            return

        premium = (tick.price / iopv - 1)
        cost    = target.get("cost_rt", 0.006)

        if premium >= target["premium_thr"] and premium - cost > self.cfg.get("min_profit_after_cost", 0.005):
            # 溢价套利：申购一篮子成分 → 场内卖 ETF
            self._handle_premium(tick, target, iopv, premium, cost)

        elif premium <= -target["discount_thr"] and abs(premium) - cost > self.cfg.get("min_profit_after_cost", 0.005):
            # 折价套利：场内买 ETF → 赎回成分股卖出
            self._handle_discount(tick, target, iopv, premium, cost)

    def _handle_premium(self, tick: Tick, target: dict, iopv: float,
                        premium: float, cost: float):
        profit  = premium - cost
        max_cny = min(self._max_allowed_cny(),
                      self.cfg.get("max_position_cny", 125000))
        if max_cny < 5000:
            return

        # ETF 最小申购：通常 50万份，取 min(可用资金, 限额) / 净值
        min_apply_unit = target.get("min_apply_unit", 500000)
        qty = int(max_cny / iopv / min_apply_unit) * min_apply_unit
        if qty <= 0:
            qty = min_apply_unit

        self._emit_signal(Signal(
            strategy    = self.name,
            symbol_buy  = tick.symbol,
            symbol_sell = None,
            action      = "BUY_APPLY",    # 申购套利：先买入一篮子或直接场内申购
            price_buy   = iopv,
            qty         = qty,
            amount_cny  = qty * iopv,
            reason      = (
                f"{tick.symbol} 场内溢价 {premium*100:.2f}% > 阈值"
                f"{target['premium_thr']*100:.1f}%，"
                f"扣成本净利 {profit*100:.2f}%，"
                f"IOPV={iopv:.4f} 场内={tick.price:.4f}"
            ),
            extra = {"premium_pct": round(premium*100, 3), "iopv": iopv, "profit_pct": round(profit*100,3)}
        ))

    def _handle_discount(self, tick: Tick, target: dict, iopv: float,
                         premium: float, cost: float):
        profit  = abs(premium) - cost
        max_cny = min(self._max_allowed_cny(),
                      self.cfg.get("max_position_cny", 125000))
        if max_cny < 5000:
            return

        qty = int(max_cny / tick.price / 100) * 100

        self._emit_signal(Signal(
            strategy    = self.name,
            symbol_buy  = tick.symbol,
            symbol_sell = None,
            action      = "BUY",
            price_buy   = tick.price,
            qty         = qty,
            amount_cny  = qty * tick.price,
            reason      = (
                f"{tick.symbol} 场内折价 {abs(premium)*100:.2f}% > 阈值"
                f"{target['discount_thr']*100:.1f}%，"
                f"赎回套利净利 {profit*100:.2f}%"
            ),
            extra = {"premium_pct": round(premium*100, 3), "iopv": iopv}
        ))

    def _find_target(self, symbol: str) -> dict:
        for t in self.cfg.get("targets", []):
            if t["etf_code"] == symbol:
                return t
        return {}

    def _estimate_iopv(self, target: dict) -> float:
        """
        用行情管理器中缓存的指数价格 × 汇率估算IOPV。
        这是次优方案，仅当实时IOPV不可用时使用。
        """
        try:
            import sys
            sys.path.insert(0, "..")
            from modules.price_cache import get_price, get_fx
            idx_price = get_price(target.get("index_ticker", ""))
            fx        = get_fx(target.get("fx_pair", "USDCNY=X"), 7.25)
            if idx_price and fx:
                # 取上一日场内价 / (上一日指数 × 汇率) 作为系数
                return idx_price * fx * target.get("nav_ratio", 1.0)
        except Exception:
            pass
        return 0.0
