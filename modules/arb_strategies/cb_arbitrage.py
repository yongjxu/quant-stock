# -*- coding: utf-8 -*-
"""
策略2：可转债套利
  (1) 折价转股套利：市价 < 转股价值 → 买入转债→转股→卖正股
  (2) 低价双底防御组合：价格100~115区间的纯债底转债
  (3) 下修套利：高溢价+低价+回售压力 → 博弈下修转股价
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from modules.price_cache import get_price

logger = logging.getLogger(__name__)

# 典型可转债（code: 转债代码, stock: 正股代码, conv_price: 转股价）
# 实际使用建议接 tushare/akshare 实时拉取全量可转债数据
SAMPLE_CBS = [
    {"name": "宁行转债", "cb_code": "127043.SZ", "stock_code": "002142.SZ", "conv_price": 13.51, "par": 100},
    {"name": "浦发转债", "cb_code": "110059.SS", "stock_code": "600000.SS", "conv_price": 10.06, "par": 100},
    {"name": "招银转债", "cb_code": "110047.SS", "stock_code": "600036.SS", "conv_price": 29.89, "par": 100},
    {"name": "兴业转债", "cb_code": "113052.SS", "stock_code": "601166.SS", "conv_price": 22.19, "par": 100},
    {"name": "南银转债", "cb_code": "113050.SS", "stock_code": "601009.SS", "conv_price": 7.78,  "par": 100},
]

COST_CB_BUY  = 0.0010   # 买入转债成本（无佣金，只有印花）
COST_STOCK   = 0.0013   # 卖出正股成本（佣金+印花）


@dataclass
class CBArbitrageSignal:
    sub_type:       str         # "折价转股" | "低价双底" | "下修博弈"
    name:           str
    cb_code:        str
    stock_code:     str
    cb_price:       float       # 转债市价（元/张，100面值）
    stock_price:    float       # 正股当前价
    conv_price:     float       # 转股价
    conv_value:     float       # 转股价值 = (100/转股价) × 正股价
    premium_pct:    float       # 转股溢价率 = (转债价/转股价值-1) × 100
    action:         str
    profit_est:     float       # 预期净利 %（折价套利才有确定值）
    confidence:     str
    reason:         str
    generated_at:   str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def scan_cb_arbitrage() -> list[CBArbitrageSignal]:
    signals = []

    for cb in SAMPLE_CBS:
        try:
            cb_px    = get_price(cb["cb_code"])
            stock_px = get_price(cb["stock_code"])
            if not cb_px or not stock_px:
                continue

            # 转股价值（每张转债可换到的股票市值）
            shares_per_bond = cb["par"] / cb["conv_price"]
            conv_value      = shares_per_bond * stock_px

            # 转股溢价率
            premium = (cb_px / conv_value - 1) * 100

            # ── (1) 折价转股套利（最优先，无风险） ──────────────
            if premium < -0.5:   # 折价超 0.5%
                profit = abs(premium) / 100 - COST_CB_BUY - COST_STOCK
                signals.append(CBArbitrageSignal(
                    sub_type    = "折价转股",
                    name        = cb["name"],
                    cb_code     = cb["cb_code"],
                    stock_code  = cb["stock_code"],
                    cb_price    = round(cb_px, 3),
                    stock_price = round(stock_px, 3),
                    conv_price  = cb["conv_price"],
                    conv_value  = round(conv_value, 3),
                    premium_pct = round(premium, 3),
                    action      = f"买入{cb['name']}→申请转股→次日卖出正股",
                    profit_est  = round(profit * 100, 3),
                    confidence  = "high" if profit > 0.003 else "medium",
                    reason      = (f"转债市价{cb_px:.2f}元 < 转股价值{conv_value:.2f}元，"
                                   f"折价{abs(premium):.2f}%，扣成本净利约{profit*100:.3f}%。"
                                   f"操作：买{cb_px:.2f}→转股({shares_per_bond:.2f}股)→卖{stock_px:.3f}×{shares_per_bond:.2f}"),
                ))

            # ── (2) 低价双底防御（独立 if，不被其他分支遮蔽）────
            # 排除折价转股已覆盖的情况（premium<-0.5）
            if 100 <= cb_px <= 115 and premium >= -0.5:
                signals.append(CBArbitrageSignal(
                    sub_type    = "低价双底",
                    name        = cb["name"],
                    cb_code     = cb["cb_code"],
                    stock_code  = cb["stock_code"],
                    cb_price    = round(cb_px, 3),
                    stock_price = round(stock_px, 3),
                    conv_price  = cb["conv_price"],
                    conv_value  = round(conv_value, 3),
                    premium_pct = round(premium, 3),
                    action      = "底仓配置，配合行业ETF反向对冲",
                    profit_est  = 0.0,
                    confidence  = "medium",
                    reason      = (f"{cb['name']} 价格{cb_px:.2f}元处于低价双底区间(100~115)，"
                                   f"纯债底支撑下行风险有限，持有吃息+等待正股上涨或下修。"
                                   f"当前转股溢价率{premium:.1f}%"),
                ))

            # ── (3) 下修套利（独立 if，与低价双底并存） ──────────
            # 高溢价（>30%）+ 低价（<106）→ 公司有回售压力，可能下修转股价
            if premium > 30 and cb_px < 106:
                signals.append(CBArbitrageSignal(
                    sub_type    = "下修博弈",
                    name        = cb["name"],
                    cb_code     = cb["cb_code"],
                    stock_code  = cb["stock_code"],
                    cb_price    = round(cb_px, 3),
                    stock_price = round(stock_px, 3),
                    conv_price  = cb["conv_price"],
                    conv_value  = round(conv_value, 3),
                    premium_pct = round(premium, 3),
                    action      = "小仓位买入，博弈下修转股价",
                    profit_est  = 0.0,
                    confidence  = "low",
                    reason      = (f"{cb['name']} 转股溢价{premium:.0f}%（偏高）+ 价格{cb_px:.2f}（偏低），"
                                   f"公司面临回售压力，可能主动下修转股价（{cb['conv_price']}→更低）。"
                                   f"下修后转股价值提升，转债价格随之上涨。属于低赔率/高胜率博弈。"),
                ))
        except Exception as e:
            logger.debug(f"[cb_arb] {cb['name']}: {e}")

    # 折价优先，其次低价，最后下修
    order = {"折价转股": 0, "低价双底": 1, "下修博弈": 2}
    signals.sort(key=lambda s: (order.get(s.sub_type, 3), -abs(s.premium_pct)))
    return signals
