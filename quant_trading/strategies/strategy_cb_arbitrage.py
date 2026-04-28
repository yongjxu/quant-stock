# -*- coding: utf-8 -*-
"""
策略：可转债折价转股套利
逻辑：
  转债市价 < 转股价值 (= 100/转股价 × 正股价) → 折价套利
  操作：买入转债 → T+1 申请转股 → T+2 卖出正股

约束：
  - 折价需扣除双边成本（转债手续费 + 正股印花+手续费）
  - 最大持有天数 = 1（折价套利为无风险，快进快出）
  - 禁止在折价 < min_discount_pct 时操作
  - 正股涨停时无法卖出，风险升高（需检查涨停保护）
"""
from core.event_bus import Event
from data.market_data import Tick
from strategies.base_strategy import BaseStrategy, Signal

# 交易成本（单边）
COST_CB_BUY  = 0.001    # 转债买入成本（无印花，仅佣金）
COST_STOCK   = 0.0013   # 正股卖出成本（佣金 + 印花税）


class CBArbitrageStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "cb_arbitrage"

    def init(self):
        watch = self.cfg.get("watch_list", [])
        for item in watch:
            self.market_data.subscribe(item["cb_code"])
            self.market_data.subscribe(item["stock_code"])
        self.log.info("cb_arb_init", watch_count=len(watch))

    def on_tick(self, event: Event):
        tick: Tick = event.data
        # 找到以该 symbol 为转债的品种
        item = self._find_by_cb(tick.symbol)
        if not item:
            return

        cb_price    = tick.price
        stock_tick  = self.market_data.get_tick(item["stock_code"])
        if not stock_tick or stock_tick.price <= 0:
            return

        stock_price  = stock_tick.price
        conv_price   = item["conv_price"]
        par          = item.get("par", 100)

        # 转股价值
        conv_value = (par / conv_price) * stock_price
        # 折价率（负=折价）
        premium = (cb_price / conv_value - 1) * 100

        min_discount = self.cfg.get("min_discount_pct", 0.5)
        if premium >= -min_discount:
            return    # 折价不够

        # 扣成本后净收益
        cost_total = (COST_CB_BUY + COST_STOCK) * 100
        net_profit = abs(premium) - cost_total
        if net_profit <= 0:
            return

        # 涨停保护：正股今日涨幅已接近10%，卖出风险增加
        if stock_tick.change_pct >= 9.5:
            self.log.warning("stock_limit_up_risk",
                             symbol=item["stock_code"],
                             change_pct=stock_tick.change_pct)
            return

        max_cny = min(self._max_allowed_cny(),
                      self.cfg.get("max_position_cny", 75000))
        if max_cny < 1000:
            return

        # 转债以张计（1张=100元面值）
        lots = int(max_cny / cb_price / 10) * 10    # 整10张
        if lots <= 0:
            return

        self._emit_signal(Signal(
            strategy    = self.name,
            symbol_buy  = item["cb_code"],
            symbol_sell = item["stock_code"],
            action      = "CB_ARB",
            price_buy   = cb_price,
            price_sell  = stock_price,
            qty         = lots,
            amount_cny  = lots * cb_price,
            reason      = (
                f"{item['name']} 折价转股套利："
                f"转债{cb_price:.2f}元，转股价值{conv_value:.2f}元，"
                f"折价{abs(premium):.2f}%，扣成本净利{net_profit:.2f}%"
            ),
            extra = {
                "conv_value": round(conv_value, 3),
                "premium_pct": round(premium, 3),
                "net_profit_pct": round(net_profit, 3),
                "conv_price": conv_price,
            }
        ))

    def _find_by_cb(self, symbol: str) -> dict:
        for item in self.cfg.get("watch_list", []):
            if item["cb_code"] == symbol:
                return item
        return {}
