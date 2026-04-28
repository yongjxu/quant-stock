# -*- coding: utf-8 -*-
"""
策略1：跨境 ETF 折溢价套利
- 境外指数（纳指/标普/恒生科技/日经）对应 QDII ETF 场内价格 vs 估算净值
- 溢价 > 阈值 → 申购套利信号；折价 > 阈值 → 买入赎回信号
- 数据源：yfinance（境外指数）+ yfinance/tushare（ETF 场内价）
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import Optional
import numpy as np

from modules.price_cache import get_price, get_history, get_fx

logger = logging.getLogger(__name__)

# ── 标的配置 ─────────────────────────────────────────────────────
# etf_code: A 股场内代码 | index_ticker: yfinance 对应境外指数代码
# fx_pair: 汇率 ticker | cost_rt: 双边交易成本估算
ETF_MAP = [
    {
        "name":        "纳指 ETF（159632）",
        "etf_code":    "159632.SZ",
        "index_ticker":"^NDX",          # 纳斯达克 100
        "fx_pair":     "USDCNY=X",
        "base_nav":    None,            # 若 tushare 可用则实时拉；否则用指数折算
        "cost_rt":     0.006,           # 申购赎回 + 冲击成本
        "premium_thr": 0.012,           # 溢价 > 1.2% 触发申购套利
        "discount_thr":0.010,           # 折价 > 1.0% 触发赎回套利
    },
    {
        "name":        "标普 500ETF（159655）",
        "etf_code":    "159655.SZ",
        "index_ticker":"^GSPC",
        "fx_pair":     "USDCNY=X",
        "base_nav":    None,
        "cost_rt":     0.006,
        "premium_thr": 0.012,
        "discount_thr":0.010,
    },
    {
        "name":        "恒生科技 ETF（513130）",
        "etf_code":    "513130.SS",
        "index_ticker":"^HSTECH",
        "fx_pair":     "HKDCNY=X",
        "base_nav":    None,
        "cost_rt":     0.005,
        "premium_thr": 0.015,
        "discount_thr":0.012,
    },
    {
        "name":        "日经 ETF（513520）",
        "etf_code":    "513520.SS",
        "index_ticker":"^N225",
        "fx_pair":     "JPYCNY=X",
        "base_nav":    None,
        "cost_rt":     0.006,
        "premium_thr": 0.015,
        "discount_thr":0.012,
    },
    {
        "name":        "中概互联 ETF（513050）",
        "etf_code":    "513050.SS",
        "index_ticker":"^HSTECH",
        "fx_pair":     "HKDCNY=X",
        "base_nav":    None,
        "cost_rt":     0.005,
        "premium_thr": 0.015,
        "discount_thr":0.012,
    },
]


@dataclass
class ETFPremiumSignal:
    name:           str
    etf_code:       str
    etf_price:      float
    est_nav:        float
    premium_pct:    float       # 正=溢价，负=折价
    action:         str         # "申购套利" | "赎回套利" | "观望"
    profit_est:     float       # 扣除成本后预期收益%
    confidence:     str         # "high" | "medium" | "low"
    reason:         str
    index_price:    float = 0.0
    fx_rate:        float = 0.0
    cost_rt:        float = 0.006
    generated_at:   str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


_FX_DEFAULTS = {"USDCNY=X": 7.25, "HKDCNY=X": 0.93, "JPYCNY=X": 0.048}


def _get_etf_price(etf_code: str) -> Optional[float]:
    return get_price(etf_code)


def _get_fx_rate(fx_pair: str) -> float:
    rate = get_fx(fx_pair, default=0.0)
    if rate > 0:
        return rate
    return _FX_DEFAULTS.get(fx_pair, 1.0)


def _estimate_nav(cfg: dict) -> Optional[float]:
    """用境外指数近期收盘价 × 汇率 估算 ETF 净值（前日比例校准）"""
    idx_hist = get_history(cfg["index_ticker"], period="5d")
    if idx_hist is None or len(idx_hist) < 2:
        return None

    fx = _get_fx_rate(cfg["fx_pair"])
    idx_price = float(idx_hist.iloc[-1])

    etf_hist = get_history(cfg["etf_code"], period="5d")
    if etf_hist is not None and len(etf_hist) >= 2:
        ratio = float(etf_hist.iloc[-2]) / (float(idx_hist.iloc[-2]) * fx)
        return idx_price * fx * ratio
    return None


def scan_etf_premium(min_profit: float = 0.005) -> list[ETFPremiumSignal]:
    """
    扫描所有跨境 ETF 折溢价机会。
    min_profit: 扣除成本后最低收益率（默认 0.5%）
    """
    signals = []
    for cfg in ETF_MAP:
        try:
            etf_px  = _get_etf_price(cfg["etf_code"])
            est_nav = _estimate_nav(cfg)
            if not etf_px or not est_nav or est_nav <= 0:
                logger.debug(f"[etf_premium] {cfg['name']} 数据不足")
                continue

            premium = (etf_px - est_nav) / est_nav   # 正=溢价，负=折价
            cost    = cfg["cost_rt"]

            if premium >= cfg["premium_thr"]:
                # 溢价：申购一篮子 → 场内卖出 ETF
                profit  = premium - cost
                action  = "申购套利"
                conf    = "high" if profit > 0.02 else "medium"
                reason  = (f"场内溢价{premium*100:.2f}%（>{cfg['premium_thr']*100:.1f}%阈值），"
                           f"申购净值{est_nav:.4f}→场内卖{etf_px:.4f}，"
                           f"扣成本净利约{profit*100:.2f}%")
            elif abs(premium) >= cfg["discount_thr"] and premium < 0:
                # 折价：场内买 ETF → 赎回成分股卖出
                profit  = abs(premium) - cost
                action  = "赎回套利"
                conf    = "high" if profit > 0.02 else "medium"
                reason  = (f"场内折价{abs(premium)*100:.2f}%（>{cfg['discount_thr']*100:.1f}%阈值），"
                           f"场内买{etf_px:.4f}→赎回净值{est_nav:.4f}，"
                           f"扣成本净利约{profit*100:.2f}%")
            else:
                profit = 0.0
                action = "观望"
                reason = f"折溢价{premium*100:.2f}%，未达阈值"

            if action == "观望" and abs(premium) < 0.005:
                continue   # 太小不展示

            if profit < min_profit and action != "观望":
                action = "关注"   # 已过阈值但扣成本后太薄

            signals.append(ETFPremiumSignal(
                name        = cfg["name"],
                etf_code    = cfg["etf_code"],
                etf_price   = round(etf_px, 4),
                est_nav     = round(est_nav, 4),
                premium_pct = round(premium * 100, 3),
                action      = action,
                profit_est  = round(profit * 100, 3),
                confidence  = conf if action not in ("观望","关注") else "low",
                reason      = reason,
                cost_rt     = cost,
            ))
        except Exception as e:
            logger.warning(f"[etf_premium] {cfg['name']} 扫描失败: {e}")

    signals.sort(key=lambda s: abs(s.premium_pct), reverse=True)
    return signals
