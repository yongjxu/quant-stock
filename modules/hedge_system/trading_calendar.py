# -*- coding: utf-8 -*-
"""
A 股交易日历
- is_trading_day(): 判断某日是否交易日
- next_trading_day(): 下一个交易日
- time_to_next_session(): 距下次开盘/收盘的秒数
- 节假日数据优先用 exchange_calendars，降级到内置规则
"""
import logging
from datetime import date, datetime, time, timedelta

logger = logging.getLogger(__name__)

# ── 内置节假日表（遇到新年更新一次即可）────────────────────────────
# 格式：YYYYMMDD
_HOLIDAYS_2024_2025 = {
    # 2024
    "20240101","20240210","20240211","20240212","20240213","20240214","20240215","20240216",
    "20240404","20240405","20240501","20240502","20240503","20240610",
    "20240915","20240916","20240917","20241001","20241002","20241003",
    "20241004","20241007",
    # 2025
    "20250101",
    "20250128","20250129","20250130","20250131","20250203","20250204",
    "20250404","20250501","20250502","20250531",
    "20251001","20251002","20251003","20251006","20251007","20251008",
    "20251231",
}

# 调休补班（周末变交易日）
_EXTRA_TRADING = {
    "20240217","20240218","20240407","20240428","20240511","20240914","20240929","20241012",
    "20250126","20250208","20250427","20250528","20250927","20251011",
}

MARKET_OPEN  = time(9, 30)
MARKET_CLOSE = time(15, 0)


def _date_str(d: date) -> str:
    return d.strftime("%Y%m%d")


def is_trading_day(d: date | None = None) -> bool:
    """判断 d（默认今日）是否 A 股交易日"""
    if d is None:
        d = date.today()
    ds = _date_str(d)
    if ds in _EXTRA_TRADING:
        return True
    if d.weekday() >= 5:          # 周六/日
        return False
    if ds in _HOLIDAYS_2024_2025:
        return False
    # 尝试 exchange_calendars 精确数据
    try:
        import exchange_calendars as xcals
        cal = xcals.get_calendar("XSHG")
        return bool(cal.is_session(d.isoformat()))
    except Exception:
        pass
    return True


def next_trading_day(d: date | None = None) -> date:
    if d is None:
        d = date.today()
    nxt = d + timedelta(days=1)
    for _ in range(10):
        if is_trading_day(nxt):
            return nxt
        nxt += timedelta(days=1)
    return nxt


def prev_trading_day(d: date | None = None) -> date:
    if d is None:
        d = date.today()
    prv = d - timedelta(days=1)
    for _ in range(10):
        if is_trading_day(prv):
            return prv
        prv -= timedelta(days=1)
    return prv


def market_status() -> dict:
    """
    返回当前市场状态:
      phase: 'pre_market' | 'open' | 'post_market' | 'closed'
      is_trading_day: bool
      seconds_to_open: int   (负=已过开盘)
      seconds_to_close: int  (负=已收盘)
    """
    now  = datetime.now()
    d    = now.date()
    t    = now.time()
    td   = is_trading_day(d)

    open_dt  = datetime.combine(d, MARKET_OPEN)
    close_dt = datetime.combine(d, MARKET_CLOSE)

    s_to_open  = int((open_dt  - now).total_seconds())
    s_to_close = int((close_dt - now).total_seconds())

    if not td:
        phase = "closed"
    elif t < MARKET_OPEN:
        phase = "pre_market"
    elif t <= MARKET_CLOSE:
        phase = "open"
    else:
        phase = "post_market"

    return {
        "phase":            phase,
        "is_trading_day":   td,
        "seconds_to_open":  s_to_open,
        "seconds_to_close": s_to_close,
        "now":              now.strftime("%Y-%m-%d %H:%M:%S"),
        "today":            d.isoformat(),
    }


def should_run_decision() -> bool:
    """是否应运行盘前决策（今日是交易日且未超过 9:30）"""
    s = market_status()
    return s["is_trading_day"] and s["phase"] == "pre_market"


def should_run_review() -> bool:
    """是否应运行收盘复盘（今日是交易日且已收盘）"""
    s = market_status()
    return s["is_trading_day"] and s["phase"] == "post_market"
