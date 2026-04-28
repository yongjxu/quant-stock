# -*- coding: utf-8 -*-
"""
策略4：同指数多 ETF 价差套利
同一指数不同基金公司产品短期收益率不同步，产生可套利价差。
正确逻辑：比较近期收益率偏离（不比较绝对价格，绝对价格无意义）
操作：高估 ETF（近期超涨）减仓/卖出 + 低估 ETF（近期落后）买入
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from modules.price_cache import get_histories_batch

logger = logging.getLogger(__name__)

# ── 同指数 ETF 组 ─────────────────────────────────────────────────
INDEX_ETF_GROUPS = [
    {
        "index_name": "沪深300",
        "etfs": [
            {"code": "510300.SS", "name": "华泰柏瑞沪深300"},
            {"code": "159919.SZ", "name": "嘉实沪深300"},
            {"code": "510310.SS", "name": "易方达沪深300"},
            {"code": "159915.SZ", "name": "汇添富沪深300"},
        ],
        "spread_thr": 0.0015,   # 收益率价差 > 0.15% 触发
        "cost_rt":    0.0004,
        "lookback":   5,        # 比较近N日涨跌幅
    },
    {
        "index_name": "中证500",
        "etfs": [
            {"code": "510500.SS", "name": "南方中证500"},
            {"code": "159922.SZ", "name": "嘉实中证500"},
            {"code": "512500.SS", "name": "博时中证500"},
        ],
        "spread_thr": 0.0015,
        "cost_rt":    0.0004,
        "lookback":   5,
    },
    {
        "index_name": "科创50",
        "etfs": [
            {"code": "588000.SS", "name": "华夏科创50"},
            {"code": "588080.SS", "name": "易方达科创50"},
            {"code": "588030.SS", "name": "华安科创50"},
        ],
        "spread_thr": 0.002,
        "cost_rt":    0.0004,
        "lookback":   5,
    },
    {
        "index_name": "红利ETF",
        "etfs": [
            {"code": "510880.SS", "name": "华泰柏瑞红利"},
            {"code": "515180.SS", "name": "华泰柏瑞红利低波"},
            {"code": "159905.SZ", "name": "红利低波100"},
        ],
        "spread_thr": 0.002,
        "cost_rt":    0.0004,
        "lookback":   5,
    },
    {
        "index_name": "中证1000",
        "etfs": [
            {"code": "512100.SS", "name": "南方中证1000"},
            {"code": "159845.SZ", "name": "嘉实中证1000"},
            {"code": "560010.SS", "name": "华夏中证1000"},
        ],
        "spread_thr": 0.002,
        "cost_rt":    0.0004,
        "lookback":   5,
    },
]


@dataclass
class SameIndexETFSignal:
    index_name:   str
    buy_code:     str
    buy_name:     str
    buy_price:    float
    buy_ret:      float          # 近N日收益率 %
    sell_code:    str
    sell_name:    str
    sell_price:   float
    sell_ret:     float          # 近N日收益率 %
    spread_pct:   float          # 收益率价差（%），即相对偏离
    profit_est:   float          # 扣成本后净利（%）
    lookback_days: int
    confidence:   str
    reason:       str
    generated_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def scan_same_index_spread(min_profit: float = 0.001) -> list[SameIndexETFSignal]:
    """
    扫描同指数 ETF 近期收益率偏离（不比较绝对价格）。
    min_profit: 扣成本后最低净利（默认 0.1%）
    """
    signals = []

    for grp in INDEX_ETF_GROUPS:
        codes    = [e["code"] for e in grp["etfs"]]
        lookback = grp.get("lookback", 5)
        hists    = get_histories_batch(codes, period="15d")

        # 计算近 lookback 日收益率
        valid = []
        for e in grp["etfs"]:
            h = hists.get(e["code"])
            if h is None or len(h) < lookback + 1:
                continue
            ret   = (float(h.iloc[-1]) / float(h.iloc[-lookback - 1]) - 1) * 100
            price = float(h.iloc[-1])
            valid.append((e, price, ret))

        if len(valid) < 2:
            continue

        # 按收益率排序：低收益(低估) → 高收益(高估)
        valid.sort(key=lambda x: x[2])
        low_etf,  low_px,  low_ret  = valid[0]
        high_etf, high_px, high_ret = valid[-1]

        spread = (high_ret - low_ret) / 100   # 收益率价差（小数）
        profit = spread - grp["cost_rt"] * 2

        if spread < grp["spread_thr"]:
            continue
        if profit < min_profit:
            continue

        conf   = "high" if profit > 0.003 else "medium"
        reason = (f"{grp['index_name']} 近{lookback}日收益偏离 {spread*100:.3f}%：\n"
                  f"  落后(买入)：{low_etf['name']}({low_etf['code']}) "
                  f"¥{low_px:.4f}，近{lookback}日 {low_ret:+.3f}%\n"
                  f"  超涨(卖出)：{high_etf['name']}({high_etf['code']}) "
                  f"¥{high_px:.4f}，近{lookback}日 {high_ret:+.3f}%\n"
                  f"  扣双边成本后净利约 {profit*100:.3f}%")

        signals.append(SameIndexETFSignal(
            index_name    = grp["index_name"],
            buy_code      = low_etf["code"],
            buy_name      = low_etf["name"],
            buy_price     = round(low_px, 4),
            buy_ret       = round(low_ret, 4),
            sell_code     = high_etf["code"],
            sell_name     = high_etf["name"],
            sell_price    = round(high_px, 4),
            sell_ret      = round(high_ret, 4),
            spread_pct    = round(spread * 100, 4),
            profit_est    = round(profit * 100, 4),
            lookback_days = lookback,
            confidence    = conf,
            reason        = reason,
        ))

    signals.sort(key=lambda s: s.profit_est, reverse=True)
    return signals
