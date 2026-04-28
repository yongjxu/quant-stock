# -*- coding: utf-8 -*-
"""
策略6：AH 股比价套利
- AH 溢价指数极端偏离时信号触发
- 溢价极高：持港股折价标的，清 A 股同行业高估
- 溢价收敛：反向切换
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from modules.price_cache import get_price, get_fx

logger = logging.getLogger(__name__)

# 典型 AH 股标的（A 股代码 + H 股 yfinance 代码）
AH_PAIRS = [
    {"name": "工商银行",   "a": "601398.SS", "h": "1398.HK", "sector": "银行"},
    {"name": "建设银行",   "a": "601939.SS", "h": "0939.HK", "sector": "银行"},
    {"name": "招商银行",   "a": "600036.SS", "h": "3968.HK", "sector": "银行"},
    {"name": "中国平安",   "a": "601318.SS", "h": "2318.HK", "sector": "保险"},
    {"name": "中国人保",   "a": "601319.SS", "h": "1339.HK", "sector": "保险"},
    {"name": "中国石油",   "a": "601857.SS", "h": "0857.HK", "sector": "能源"},
    {"name": "中国石化",   "a": "600028.SS", "h": "0386.HK", "sector": "能源"},
    {"name": "中国海洋石油","a":"600938.SS", "h": "0883.HK", "sector": "能源"},
    {"name": "中国移动",   "a": "600941.SS", "h": "0941.HK", "sector": "电信"},
    {"name": "中国联通",   "a": "600050.SS", "h": "0762.HK", "sector": "电信"},
    {"name": "兖矿能源",   "a": "600188.SS", "h": "1171.HK", "sector": "煤炭"},
    {"name": "华泰证券",   "a": "601688.SS", "h": "6886.HK", "sector": "券商"},
    {"name": "中信证券",   "a": "600030.SS", "h": "6030.HK", "sector": "券商"},
]

HKDCNY_DEFAULT = 0.930   # 港元兑人民币（HKD 钉住 USD，正常范围 0.88~0.96）


@dataclass
class AHPremiumSignal:
    name:           str
    sector:         str
    a_code:         str
    h_code:         str
    a_price_cny:    float
    h_price_cny:    float       # H 股价格换算成人民币
    premium_pct:    float       # A 股相对 H 股溢价%（正=A溢价）
    action:         str         # "持港清A" | "持A清港" | "观望"
    confidence:     str
    reason:         str
    generated_at:   str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def _get_hkd_cny() -> float:
    """
    获取 HKD/CNY 汇率（交叉汇率校验）。
    yfinance HKDCNY=X 有时返回错误值（如 0.87，实际应为 ~0.93）。
    HKD/CNY = (USD/CNY) / (USD/HKD)，合理范围 0.88~0.96。
    """
    try:
        usd_cny = get_price("USDCNY=X") or get_price("CNY=X")
        usd_hkd = get_price("USDHKD=X") or 7.78
        if usd_cny and 6.5 < usd_cny < 8.5 and 7.6 < usd_hkd < 7.9:
            cross = usd_cny / usd_hkd
            if 0.88 <= cross <= 0.96:
                return round(cross, 4)
    except Exception:
        pass
    direct = get_price("HKDCNY=X")
    if direct and 0.88 <= direct <= 0.96:
        return direct
    return HKDCNY_DEFAULT


def scan_ah_premium(premium_high: float = 130.0,
                    premium_low:  float = 110.0) -> list[AHPremiumSignal]:
    """
    AH 溢价以指数惯例表示：(A价/H价折人民币) × 100
      100 = 平价，130 = A 比 H 贵 30%，< 100 = A 比 H 便宜
    premium_high: 溢价指数 > 此值触发「持港清A」（默认130，即A贵30%）
    premium_low:  溢价指数 < 此值信号减弱（默认110，即A贵10%以内）
    """
    signals = []
    fx      = _get_hkd_cny()
    for pair in AH_PAIRS:
        try:
            a_px = get_price(pair["a"])
            h_px = get_price(pair["h"])
            if not a_px or not h_px:
                continue

            h_cny   = h_px * fx
            # AH 溢价指数惯例：100=平价，130=A贵30%
            premium = (a_px / h_cny) * 100

            if premium > premium_high:
                action = "持港清A"
                conf   = "high" if premium > 150 else "medium"
                reason = (f"AH溢价指数 {premium:.1f}（>{premium_high:.0f}阈值，A贵{premium-100:.1f}%），"
                          f"A={a_px:.2f}元，H={h_px:.2f}港元={h_cny:.2f}元。"
                          f"建议：买入/持有港股 {pair['h']}，卖出/减持 A 股 {pair['a']}")
            elif premium > premium_low:
                action = "观望"
                conf   = "low"
                reason = f"AH溢价指数 {premium:.1f}（A贵{premium-100:.1f}%），处于正常区间，暂观望"
            elif premium < 100:
                action = "持A清港"
                conf   = "medium"
                reason = (f"AH溢价指数 {premium:.1f}（罕见：A比H便宜{100-premium:.1f}%），"
                          f"建议买入 A 股、卖出港股")
            else:
                continue  # 100~premium_low 无信号

            if action == "观望":
                continue

            signals.append(AHPremiumSignal(
                name         = pair["name"],
                sector       = pair["sector"],
                a_code       = pair["a"],
                h_code       = pair["h"],
                a_price_cny  = round(a_px, 3),
                h_price_cny  = round(h_cny, 3),
                premium_pct  = round(premium, 2),
                action       = action,
                confidence   = conf,
                reason       = reason,
            ))
        except Exception as e:
            logger.debug(f"[ah_premium] {pair['name']}: {e}")

    signals.sort(key=lambda s: abs(s.premium_pct), reverse=True)
    return signals
