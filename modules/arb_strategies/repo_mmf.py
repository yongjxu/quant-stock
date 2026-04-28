# -*- coding: utf-8 -*-
"""
策略3 & 8：
  场内货币基金隔夜套利（策略3）
  国债逆回购 + 闲置资金联动（策略8）

逻辑：
  - 月末/季末/年末资金紧张 → 逆回购利率飙升
  - 节假日前夕场内货基溢价 + 隔夜利息
  - 闲置套利资金无缝衔接，提升现金利用率
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import Optional

from modules.price_cache import get_price

logger = logging.getLogger(__name__)

# ── 场内货基 ──────────────────────────────────────────────────────
MMF_ETFS = [
    {"code": "511990.SS", "name": "华宝现金添益(511990)", "exchange": "SH"},
    {"code": "511880.SS", "name": "银华日利(511880)",      "exchange": "SH"},
    {"code": "159001.SZ", "name": "华安日日鑫(159001)",    "exchange": "SZ"},
    {"code": "511850.SS", "name": "国泰货币(511850)",      "exchange": "SH"},
]

# 逆回购品种
REPO_CODES = {
    "GC001": {"code": "204001.SS", "name": "上交所1天逆回购", "days": 1},
    "GC007": {"code": "204007.SS", "name": "上交所7天逆回购", "days": 7},
    "R-001": {"code": "131810.SZ", "name": "深交所1天逆回购", "days": 1},
    "R-007": {"code": "131811.SZ", "name": "深交所7天逆回购", "days": 7},
}


@dataclass
class RepoMMFSignal:
    signal_type:    str         # "逆回购" | "货基套利" | "联动"
    name:           str
    action:         str
    expected_yield: float       # 年化收益率 %
    hold_days:      int         # 持有天数
    actual_days:    int         # 计息天数（节假日利息连算）
    reason:         str
    urgency:        str         # "today" | "tomorrow" | "watch"
    generated_at:   str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def _calendar_factor(today: date) -> dict:
    """计算日历因子：月末、季末、年末、节假日前"""
    from modules.hedge_system.trading_calendar import is_trading_day

    month_end   = (today.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    days_to_me  = (month_end - today).days
    quarter_end = today.month in (3, 6, 9, 12) and days_to_me <= 3

    # 节假日前：下一个工作日计息多天
    cal_days = 1
    check_date = today + timedelta(days=1)
    for _ in range(7):
        if is_trading_day(check_date):
            break
        cal_days += 1
        check_date += timedelta(days=1)

    return {
        "days_to_month_end": days_to_me,
        "is_month_end_zone": days_to_me <= 2,
        "is_quarter_end":    quarter_end,
        "is_year_end":       today.month == 12 and days_to_me <= 3,
        "holiday_bonus_days": cal_days - 1,   # 额外计息天数
        "is_pre_holiday":    cal_days > 1,
    }


def _estimate_repo_rate(factor: dict) -> dict:
    """
    根据日历因子估算逆回购利率区间。
    正常：年化 1.5%~2.5%
    月末：2.5%~5%
    季末：5%~15%
    年末：10%~30%
    节假日前：利率×(1+bonus_days)
    """
    if factor["is_year_end"]:
        base_lo, base_hi = 10.0, 30.0
        urgency = "today"
    elif factor["is_quarter_end"]:
        base_lo, base_hi = 5.0, 15.0
        urgency = "today"
    elif factor["is_month_end_zone"]:
        base_lo, base_hi = 2.5, 8.0
        urgency = "today"
    else:
        base_lo, base_hi = 1.5, 2.5
        urgency = "watch"

    bonus = factor["holiday_bonus_days"]
    if bonus > 0:
        mult = 1 + bonus
        base_lo *= mult
        base_hi *= mult
        urgency = "today"

    return {
        "rate_lo":  round(base_lo, 1),
        "rate_hi":  round(base_hi, 1),
        "urgency":  urgency,
        "actual_days": 1 + bonus,
    }


def scan_repo_mmf() -> list[RepoMMFSignal]:
    """生成逆回购 + 货基套利信号"""
    signals = []
    today   = date.today()
    factor  = _calendar_factor(today)
    rate_est = _estimate_repo_rate(factor)

    # ── 逆回购信号 ────────────────────────────────────────────────
    if rate_est["urgency"] in ("today", "tomorrow") or factor["is_pre_holiday"]:
        actual_days = rate_est["actual_days"]
        for name, repo in REPO_CODES.items():
            if repo["days"] == 1:   # 优先1天品种
                lo, hi = rate_est["rate_lo"], rate_est["rate_hi"]
                reason_parts = []
                if factor["is_year_end"]:    reason_parts.append("年末资金紧张")
                if factor["is_quarter_end"]: reason_parts.append("季末考核压力")
                if factor["is_month_end_zone"]: reason_parts.append(f"月末（还剩{factor['days_to_month_end']}天）")
                if factor["is_pre_holiday"]: reason_parts.append(f"节前利息×{actual_days}天")

                reason = "、".join(reason_parts) + f"，预期利率 {lo:.1f}%~{hi:.1f}% 年化"
                signals.append(RepoMMFSignal(
                    signal_type    = "逆回购",
                    name           = repo["name"],
                    action         = f"尾盘（14:50-15:00）买入 {name}",
                    expected_yield = round((lo + hi) / 2, 1),
                    hold_days      = repo["days"],
                    actual_days    = actual_days,
                    reason         = reason,
                    urgency        = rate_est["urgency"],
                ))

    # ── 场内货基套利信号 ─────────────────────────────────────────
    if factor["is_pre_holiday"]:
        bonus = factor["holiday_bonus_days"]
        for mmf in MMF_ETFS[:2]:   # 取前两个流动性最好的
            # 节假日前夕货基溢价 + 多天利息
            daily_yield = 2.2 / 365   # 假设年化 2.2%
            total_yield = daily_yield * (1 + bonus) * 100
            reason = (f"节前买入 {mmf['name']}，"
                      f"计{1+bonus}天利息（含{bonus}个节假日），"
                      f"预计到手约 {total_yield:.3f}%，次个交易日卖出")
            signals.append(RepoMMFSignal(
                signal_type    = "货基套利",
                name           = mmf["name"],
                action         = "今日尾盘（14:55）买入，节后首日开盘卖出",
                expected_yield = round(total_yield, 3),
                hold_days      = 1,
                actual_days    = 1 + bonus,
                reason         = reason,
                urgency        = "today",
            ))

    # ── 联动建议（逆回购+货基） ───────────────────────────────────
    if rate_est["urgency"] == "today" and factor["is_pre_holiday"]:
        signals.append(RepoMMFSignal(
            signal_type    = "联动",
            name           = "逆回购+货基联动",
            action         = "大额→逆回购，小额零散→场内货基",
            expected_yield = round(rate_est["rate_lo"], 1),
            hold_days      = 1,
            actual_days    = rate_est["actual_days"],
            reason         = (f"大额资金（≥10万元）优先买逆回购（最低10万起）；"
                              f"零散资金买场内货基（无起购限制），两者均可享节假日多天计息"),
            urgency        = "today",
        ))

    # 无信号时给个常规提示
    if not signals:
        signals.append(RepoMMFSignal(
            signal_type    = "常规",
            name           = "上交所1天逆回购(GC001)",
            action         = "尾盘闲置资金可购入",
            expected_yield = 2.0,
            hold_days      = 1,
            actual_days    = 1,
            reason         = f"当前无特殊日历因子，正常年化约1.5%~2.5%。月末/季末/节前收益显著提升",
            urgency        = "watch",
        ))

    return signals
