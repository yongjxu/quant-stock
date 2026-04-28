# -*- coding: utf-8 -*-
"""
策略5：行业强弱配对对冲（双向多头，无需融券）
核心对冲组合：防御 ⇄ 进攻、上游 ⇄ 下游、港股 ⇄ A股高估
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from modules.price_cache import get_histories_batch

logger = logging.getLogger(__name__)

# 行业 ETF 对冲配对（long_code 做多，short_code 减仓/做空保护）
HEDGE_PAIRS = [
    {
        "name":       "红利防御 vs 科技成长",
        "long_code":  "515180.SS",  # 红利低波 ETF
        "long_name":  "红利低波ETF",
        "short_code": "515790.SS",  # 新能源车 / 科技成长
        "short_name": "科技ETF",
        "logic":      "大盘下跌时红利抗跌，上涨时科技超额，整体降波动",
        "category":   "防御进攻",
    },
    {
        "name":       "高股息红利 vs AI科创",
        "long_code":  "510880.SS",  # 红利ETF
        "long_name":  "红利ETF",
        "short_code": "588000.SS",  # 科创50
        "short_name": "科创50ETF",
        "logic":      "价值/成长轮动对冲，利率敏感方向互补",
        "category":   "防御进攻",
    },
    {
        "name":       "煤炭资源 vs 白酒消费",
        "long_code":  "515220.SS",  # 煤炭ETF
        "long_name":  "煤炭ETF",
        "short_code": "512690.SS",  # 白酒ETF
        "short_name": "白酒ETF",
        "logic":      "上游资源通胀受益 vs 下游消费通缩受益，经济周期反向",
        "category":   "上游下游",
    },
    {
        "name":       "有色金属 vs 新能源车",
        "long_code":  "512400.SS",  # 有色ETF
        "long_name":  "有色ETF",
        "short_code": "515030.SS",  # 新能源车ETF
        "short_name": "新能源车ETF",
        "logic":      "金属原料供给 vs 终端需求，价格传导链对冲",
        "category":   "上游下游",
    },
    {
        "name":       "港股高股息 vs A股高估题材",
        "long_code":  "513600.SS",  # 港股通低波红利
        "long_name":  "港股红利ETF",
        "short_code": "159996.SZ",  # A股科技/AI题材
        "short_name": "科技消费ETF",
        "logic":      "港股低估+高息 vs A股溢价+高估，AH价差套利思路",
        "category":   "港A对冲",
    },
    {
        "name":       "银行 vs 券商",
        "long_code":  "512800.SS",  # 银行ETF
        "long_name":  "银行ETF",
        "short_code": "512880.SS",  # 证券ETF
        "short_name": "证券ETF",
        "logic":      "银行低波稳健 vs 券商高Beta，市场情绪反向利用",
        "category":   "金融内部",
    },
]


@dataclass
class SectorHedgeSignal:
    name:           str
    category:       str
    long_code:      str
    long_name:      str
    long_price:     float
    short_code:     str
    short_name:     str
    short_price:    float
    spread_pct:     float       # 近期强弱价差偏离 %
    action:         str         # "加强多头" | "均衡持仓" | "观望"
    ratio_z:        float       # 价格比值的 Z-score
    confidence:     str
    logic:          str
    reason:         str
    generated_at:   str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def scan_sector_hedge(z_threshold: float = 1.5) -> list[SectorHedgeSignal]:
    """
    扫描行业强弱对冲机会。
    z_threshold: 价格比值 Z-score 触发阈值
    """
    import numpy as np
    signals = []

    all_codes = list({p["long_code"] for p in HEDGE_PAIRS} | {p["short_code"] for p in HEDGE_PAIRS})
    all_hists = get_histories_batch(all_codes, period="3mo")

    for pair in HEDGE_PAIRS:
        try:
            long_hist  = all_hists.get(pair["long_code"])
            short_hist = all_hists.get(pair["short_code"])
            if long_hist is None or short_hist is None:
                continue
            if len(long_hist) < 20 or len(short_hist) < 20:
                continue

            # 对齐时间序列
            idx    = long_hist.index.intersection(short_hist.index)
            if len(idx) < 20:
                continue
            l_s    = long_hist.loc[idx]
            s_s    = short_hist.loc[idx]

            # 价格比值及 Z-score
            ratio  = l_s / s_s
            z      = (ratio.iloc[-1] - ratio.rolling(60).mean().iloc[-1]) / \
                     (ratio.rolling(60).std().iloc[-1] + 1e-9)

            long_px  = float(l_s.iloc[-1])
            short_px = float(s_s.iloc[-1])

            # 近期相对强弱（20日涨跌幅差）
            long_ret  = (l_s.iloc[-1] / l_s.iloc[-20] - 1) * 100
            short_ret = (s_s.iloc[-1] / s_s.iloc[-20] - 1) * 100
            spread    = long_ret - short_ret

            if z > z_threshold:
                action = "多头超强，可适当均衡或减持多头"
                conf   = "medium"
            elif z < -z_threshold:
                action = "多头超弱，信号触发：加强多头仓位"
                conf   = "high" if z < -2.0 else "medium"
            else:
                action = "均衡持仓"
                conf   = "low"

            if abs(z) < 1.0:
                continue   # 偏离不明显不展示

            reason = (f"近20日：{pair['long_name']} {long_ret:+.1f}% vs "
                      f"{pair['short_name']} {short_ret:+.1f}%，"
                      f"价格比值 Z={z:.2f}，{'偏低（多头超卖）' if z<0 else '偏高（多头超买）'}")

            signals.append(SectorHedgeSignal(
                name        = pair["name"],
                category    = pair["category"],
                long_code   = pair["long_code"],
                long_name   = pair["long_name"],
                long_price  = round(long_px, 4),
                short_code  = pair["short_code"],
                short_name  = pair["short_name"],
                short_price = round(short_px, 4),
                spread_pct  = round(spread, 2),
                action      = action,
                ratio_z     = round(float(z), 3),
                confidence  = conf,
                logic       = pair["logic"],
                reason      = reason,
            ))
        except Exception as e:
            logger.debug(f"[sector_hedge] {pair['name']}: {e}")

    signals.sort(key=lambda s: abs(s.ratio_z), reverse=True)
    return signals
