# -*- coding: utf-8 -*-
"""
核心交易策略模块
严格实现五种行情类型的信号识别：
  1. 趋势行情（上升/下降趋势）
  2. 震荡行情
  3. 反弹行情
  4. 突破行情
  5. 超跌/抄底行情
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 行情类型识别
# ══════════════════════════════════════════════════════════════════

def detect_market_type(df: pd.DataFrame, params: dict) -> str:
    """
    自动识别当前行情类型
    优先级：OVERSOLD > BREAKOUT > REBOUND > UPTREND > DOWNTREND > OSCILLATION
    返回值：OVERSOLD / BREAKOUT / REBOUND / UPTREND / DOWNTREND / OSCILLATION
    """
    if df.empty or len(df) < 20:
        return "OSCILLATION"

    L = df.iloc[-1]  # 最新一行
    close = float(L["close"])

    def _v(key, default=np.nan):
        val = L.get(key, default)
        return default if (val is None or (isinstance(val, float) and np.isnan(val))) else float(val)

    ma20  = _v("ma20")
    ma60  = _v("ma60")
    ema26 = _v("ema26")
    rsi14 = _v("rsi14", 50)
    cci   = _v("cci", 0)

    # ── 1. 超跌行情 ──────────────────────────────────────────────
    if (rsi14 < params.get("oversold_rsi", 25) and
            cci < params.get("oversold_cci", -120) and
            not np.isnan(ma60) and
            close < ma60 * (1 - params.get("oversold_ma60_pct", 0.15))):
        return "OVERSOLD"

    # ── 2. 突破行情 ──────────────────────────────────────────────
    # 价格突破20日最高价（使用前一日的20日高点，排除今日本身）
    if len(df) >= 21:
        high_20d_prev = float(df["high"].iloc[:-1].rolling(20).max().iloc[-1])
        if close > high_20d_prev * 1.005:          # 突破幅度 > 0.5%
            return "BREAKOUT"

    # ── 3. 趋势/反弹 ─────────────────────────────────────────────
    trend_up   = (not np.isnan(ma20) and not np.isnan(ma60) and
                  ma20 > ma60 and close > ma20)
    trend_down = (not np.isnan(ma20) and not np.isnan(ma60) and
                  ma20 < ma60 and close < ma20)

    if trend_down and len(df) >= 3:
        # 下降趋势中出现量价齐升 -> 反弹行情
        vol_ratio = _v("vol_ratio", 1)
        prev_close = float(df["close"].iloc[-2])
        pct_change = (close - prev_close) / prev_close if prev_close > 0 else 0

        obv_now  = float(df["obv"].iloc[-1]) if "obv" in df.columns else 0
        obv_3ago = float(df["obv"].iloc[-3]) if "obv" in df.columns and len(df) >= 3 else obv_now
        obv_up   = obv_now > obv_3ago

        if (vol_ratio >= params.get("volume_amplify", 1.2) and
                pct_change >= params.get("rebound_price_change", 0.015) and
                obv_up):
            return "REBOUND"
        return "DOWNTREND"

    if trend_up:
        return "UPTREND"

    # ── 4. 震荡行情（默认） ───────────────────────────────────────
    return "OSCILLATION"


# ══════════════════════════════════════════════════════════════════
# 信号生成入口
# ══════════════════════════════════════════════════════════════════

def generate_signal(df: pd.DataFrame, market_type: str, params: dict) -> dict:
    """
    根据行情类型调用对应策略，返回交易信号字典：
    {
        "signal":     "BUY" / "SELL" / "WATCH" / "HOLD" / "STOP_LOSS",
        "reason":     "详细策略依据",
        "confidence": "高" / "中" / "低",
        "strategy":   "策略名称"
    }
    """
    if df.empty or len(df) < 20:
        return _watch("数据不足，无法判断", "低", "无策略")

    dispatch = {
        "UPTREND":     _uptrend_signal,
        "DOWNTREND":   _downtrend_signal,
        "OSCILLATION": _oscillation_signal,
        "REBOUND":     _rebound_signal,
        "BREAKOUT":    _breakout_signal,
        "OVERSOLD":    _oversold_signal,
    }
    fn = dispatch.get(market_type, lambda d, p: _watch("行情类型未知", "低", "无策略"))
    return fn(df, params)


# ──────────────────────────────────────────────────────────────────
# 策略1：上升趋势 — 等待健康回调入场
# ──────────────────────────────────────────────────────────────────
def _uptrend_signal(df: pd.DataFrame, params: dict) -> dict:
    L = df.iloc[-1]
    close = float(L["close"])

    def _v(k, d=np.nan):
        v = L.get(k, d); return d if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    ma20  = _v("ma20", close)
    ma60  = _v("ma60", close)
    macd  = _v("macd", 0)
    msig  = _v("macd_signal", 0)

    # 趋势破位判断：跌破 MA60
    if not np.isnan(ma60) and close < ma60 * 0.98:
        return {
            "signal":     "SELL",
            "reason":     f"上升趋势破位：收盘价({close:.2f})跌破MA60({ma60:.2f})超过2%，趋势终结，建议止损卖出",
            "confidence": "高",
            "strategy":   "趋势破位卖出",
        }

    # 计算近20日高点（前一日）和当前回调幅度
    recent_high = float(df["high"].iloc[:-1].rolling(20).max().iloc[-1]) if len(df) >= 21 else close
    pullback = (recent_high - close) / recent_high if recent_high > 0 else 0

    pull_min = params.get("pullback_min", 0.05)
    pull_max = params.get("pullback_max", 0.10)

    if pull_min <= pullback <= pull_max and close >= ma60 * 0.99:
        # 在健康回调区间内，检查回调是否结束（连续2日收阳）
        if len(df) >= 3:
            bull1 = float(df["close"].iloc[-1]) > float(df["open"].iloc[-1])
            bull2 = float(df["close"].iloc[-2]) > float(df["open"].iloc[-2])
            if bull1 and bull2:
                return {
                    "signal":     "BUY",
                    "reason":     f"上升趋势健康回调({pullback*100:.1f}%)结束：回调幅度在5%-10%，价格在MA60({ma60:.2f})上方，连续2日收阳确认回调结束，趋势继续，建议入场",
                    "confidence": "高",
                    "strategy":   "趋势回调买入",
                }

        return _watch(
            f"上升趋势回调中({pullback*100:.1f}%)，等待连续收阳确认回调结束，勿追高",
            "中", "趋势回调等待"
        )

    # 回调幅度未到位，趋势强劲，持仓信号
    if macd > 0 and macd > msig:
        return {
            "signal":     "HOLD",
            "reason":     f"上升趋势强劲，MACD({macd:.4f})金叉且在零轴上方，MA20({ma20:.2f})>MA60({ma60:.2f})，建议持仓待涨",
            "confidence": "高",
            "strategy":   "趋势持仓",
        }

    return {
        "signal":     "HOLD",
        "reason":     f"上升趋势延续，价格({close:.2f})>MA20({ma20:.2f})>MA60({ma60:.2f})，持仓观察",
        "confidence": "中",
        "strategy":   "趋势持仓",
    }


# ──────────────────────────────────────────────────────────────────
# 策略2：下降趋势 — 空仓或卖出
# ──────────────────────────────────────────────────────────────────
def _downtrend_signal(df: pd.DataFrame, params: dict) -> dict:
    L = df.iloc[-1]
    close = float(L["close"])

    def _v(k, d=np.nan):
        v = L.get(k, d); return d if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    ma20 = _v("ma20", close)
    ma60 = _v("ma60", close)
    macd = _v("macd", 0)
    msig = _v("macd_signal", 0)

    if macd < msig:
        return {
            "signal":     "SELL",
            "reason":     f"下降趋势确立：MA20({ma20:.2f})<MA60({ma60:.2f})，价格({close:.2f})在均线下方，MACD死叉，建议空仓观望或持仓止损",
            "confidence": "高",
            "strategy":   "趋势卖出",
        }

    return _watch(
        f"下降趋势中，MA20({ma20:.2f})<MA60({ma60:.2f})，价格({close:.2f})弱势，建议空仓等待企稳",
        "高", "趋势空仓观望"
    )


# ──────────────────────────────────────────────────────────────────
# 策略3：震荡行情 — 下轨买、上轨卖、中间观望
# ──────────────────────────────────────────────────────────────────
def _oscillation_signal(df: pd.DataFrame, params: dict) -> dict:
    L = df.iloc[-1]
    close = float(L["close"])

    def _v(k, d=np.nan):
        v = L.get(k, d); return d if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    kdj_k    = _v("kdj_k", 50)
    cci      = _v("cci", 0)
    boll_u   = _v("boll_upper", np.nan)
    boll_l   = _v("boll_lower", np.nan)
    boll_mid = _v("boll_mid", np.nan)

    cci_low  = params.get("oscillation_cci_low",  -100)
    cci_high = params.get("oscillation_cci_high",  100)
    kdj_low  = params.get("oscillation_kdj_low",    30)
    kdj_high = params.get("oscillation_kdj_high",   70)

    near_lower = (not np.isnan(boll_l)) and (close <= boll_l * 1.02)
    near_upper = (not np.isnan(boll_u)) and (close >= boll_u * 0.98)

    if near_lower and cci < cci_low and kdj_k < kdj_low:
        return {
            "signal":     "BUY",
            "reason":     f"震荡行情下轨区域：价格({close:.2f})接近布林下轨({boll_l:.2f})，CCI({cci:.1f})<-100，KDJ-K({kdj_k:.1f})<30，三项满足，符合震荡买入条件",
            "confidence": "中",
            "strategy":   "震荡下轨买入",
        }

    if near_upper and cci > cci_high and kdj_k > kdj_high:
        return {
            "signal":     "SELL",
            "reason":     f"震荡行情上轨区域：价格({close:.2f})接近布林上轨({boll_u:.2f})，CCI({cci:.1f})>100，KDJ-K({kdj_k:.1f})>70，三项满足，符合震荡卖出条件",
            "confidence": "中",
            "strategy":   "震荡上轨卖出",
        }

    mid_str = f"{boll_mid:.2f}" if not np.isnan(boll_mid) else "N/A"
    return _watch(
        f"震荡行情中间区域（布林中轨{mid_str}），CCI={cci:.1f}，KDJ-K={kdj_k:.1f}，信号不明确，建议观望等待明确高低点",
        "高", "震荡中间区域观望"
    )


# ──────────────────────────────────────────────────────────────────
# 策略4：反弹行情 — 量价齐升确认入场，乏力止盈
# ──────────────────────────────────────────────────────────────────
def _rebound_signal(df: pd.DataFrame, params: dict) -> dict:
    L = df.iloc[-1]
    close = float(L["close"])

    def _v(k, d=np.nan):
        v = L.get(k, d); return d if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    vol_ratio  = _v("vol_ratio", 1)
    vol_amplify = params.get("volume_amplify", 1.2)
    min_change  = params.get("rebound_price_change", 0.015)

    prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else close
    pct_change = (close - prev_close) / prev_close if prev_close > 0 else 0

    obv_now  = float(df["obv"].iloc[-1]) if "obv" in df.columns else 0
    obv_ago  = float(df["obv"].iloc[-3]) if "obv" in df.columns and len(df) >= 3 else obv_now
    obv_up   = obv_now > obv_ago

    # 量价齐升 -> 反弹买入
    if vol_ratio >= vol_amplify and pct_change >= min_change and obv_up:
        return {
            "signal":     "BUY",
            "reason":     f"下跌末期量价齐升：成交量是5日均量{vol_ratio:.1f}倍(>{vol_amplify}倍)，价格上涨{pct_change*100:.1f}%(>{min_change*100:.1f}%)，OBV同步上升，反弹信号确认",
            "confidence": "中",
            "strategy":   "反弹量价买入",
        }

    # 量能萎缩 + 价格回落 -> 反弹乏力止盈
    if len(df) >= 5:
        recent_vol = float(df["volume"].iloc[-3:].mean())
        prev_vol   = float(df["volume"].iloc[-6:-3].mean()) if len(df) >= 6 else recent_vol
        if prev_vol > 0 and recent_vol < prev_vol * 0.8 and close < prev_close:
            return {
                "signal":     "SELL",
                "reason":     "反弹乏力：近3日量能较前3日萎缩超20%，且价格已回落，建议止盈卖出",
                "confidence": "中",
                "strategy":   "反弹止盈",
            }

    return _watch(
        f"下跌趋势中，量价齐升信号尚未完全满足（量比{vol_ratio:.1f}，价格变化{pct_change*100:.1f}%），等待确认",
        "中", "等待反弹确认"
    )


# ──────────────────────────────────────────────────────────────────
# 策略5：突破行情 — 等待回踩确认，失败止损
# ──────────────────────────────────────────────────────────────────
def _breakout_signal(df: pd.DataFrame, params: dict) -> dict:
    L = df.iloc[-1]
    close = float(L["close"])

    # 关键压力位（20日/60日高点取较大值）
    h20 = float(df["high"].rolling(20).max().iloc[-1]) if len(df) >= 20 else close
    h60 = float(df["high"].rolling(60).max().iloc[-1]) if len(df) >= 60 else h20
    breakout_level = max(h20, h60)

    # 若价格已跌破关键位 -> 突破失败止损
    if close < breakout_level * 0.99:
        return {
            "signal":     "STOP_LOSS",
            "reason":     f"突破失败！价格({close:.2f})跌破关键突破位({breakout_level:.2f})，假突破确认，立即止损",
            "confidence": "高",
            "strategy":   "突破失败止损",
        }

    # 计算突破幅度
    breakout_pct = (close - breakout_level) / breakout_level

    # 检查回踩情况
    if len(df) >= 3:
        recent_high = float(df["high"].iloc[-3:].max())
        pullback = (recent_high - close) / recent_high if recent_high > 0 else 0
        max_pullback = breakout_pct * params.get("breakout_pullback", 0.30)

        if pullback <= max_pullback and close >= breakout_level * 0.99:
            return {
                "signal":     "BUY",
                "reason":     f"突破关键位({breakout_level:.2f})后回踩确认：突破幅度{breakout_pct*100:.1f}%，回踩幅度{pullback*100:.1f}%≤突破幅度30%，价格守住突破位，有效突破确认",
                "confidence": "高",
                "strategy":   "突破回踩买入",
            }

    return _watch(
        f"价格突破关键位({breakout_level:.2f})，突破幅度{breakout_pct*100:.1f}%，等待回踩确认，不追高入场",
        "中", "等待突破回踩确认"
    )


# ──────────────────────────────────────────────────────────────────
# 策略6：超跌行情 — 等待三重反转信号确认
# ──────────────────────────────────────────────────────────────────
def _oversold_signal(df: pd.DataFrame, params: dict) -> dict:
    L = df.iloc[-1]
    close = float(L["close"])

    def _v(k, d=np.nan):
        v = L.get(k, d); return d if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    rsi14 = _v("rsi14", 50)
    cci   = _v("cci", 0)
    macd  = _v("macd", 0)
    msig  = _v("macd_signal", 0)

    # 条件1：连续2日收阳
    cond_bull = False
    if len(df) >= 3:
        cond_bull = (float(df["close"].iloc[-1]) > float(df["open"].iloc[-1]) and
                     float(df["close"].iloc[-2]) > float(df["open"].iloc[-2]))

    # 条件2：量能放大
    vol_ratio = _v("vol_ratio", 1)
    cond_vol  = vol_ratio >= params.get("volume_amplify", 1.2)

    # 条件3：MACD金叉
    cond_macd = False
    if len(df) >= 2:
        prev_macd = float(df["macd"].iloc[-2]) if "macd" in df.columns else 0
        prev_msig = float(df["macd_signal"].iloc[-2]) if "macd_signal" in df.columns else 0
        cond_macd = (macd > msig and prev_macd <= prev_msig)

    confirmed = sum([cond_bull, cond_vol, cond_macd])

    if confirmed == 3:
        return {
            "signal":     "BUY",
            "reason":     f"超跌区域三重反转确认：RSI({rsi14:.1f})<25，CCI({cci:.1f})<-120，"
                          f"连续2日收阳✓，量能放大({vol_ratio:.1f}倍)✓，MACD金叉✓，建议轻仓试探入场",
            "confidence": "高",
            "strategy":   "超跌三重反转买入",
        }

    if confirmed == 2:
        unmet = []
        if not cond_bull: unmet.append("连续收阳")
        if not cond_vol:  unmet.append(f"量能放大(当前{vol_ratio:.1f}倍)")
        if not cond_macd: unmet.append("MACD金叉")
        return _watch(
            f"超跌区域(2/3信号确认)，仍缺：{'、'.join(unmet)}，继续等待，不盲目抄底",
            "中", "等待超跌反转确认"
        )

    return _watch(
        f"超跌区域（RSI={rsi14:.1f}，CCI={cci:.1f}），反转信号({confirmed}/3)不足，持续观望，不盲目抄底",
        "高", "超跌观望"
    )


# ══════════════════════════════════════════════════════════════════
# 行情强度评分（0-10分）
# ══════════════════════════════════════════════════════════════════

def calculate_market_score(df: pd.DataFrame, global_data: dict, params: dict) -> int:
    """综合技术指标 + 全球市场联动，给出0-10分的行情强度评分"""
    score = 5.0

    if df.empty or len(df) < 20:
        return int(score)

    L = df.iloc[-1]

    def _v(k, d=np.nan):
        v = L.get(k, d); return d if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    close = float(L["close"])
    ma20  = _v("ma20")
    ma60  = _v("ma60")
    macd  = _v("macd", 0)
    msig  = _v("macd_signal", 0)
    rsi14 = _v("rsi14", 50)
    vol_ratio = _v("vol_ratio", 1)

    # 价格与均线关系 (+/-2分)
    if not (np.isnan(ma20) or np.isnan(ma60)):
        if close > ma20 > ma60:
            score += 2
        elif close > ma20:
            score += 1
        elif close < ma20 < ma60:
            score -= 2
        elif close < ma20:
            score -= 1

    # MACD状态 (+/-1分)
    if macd > 0 and macd > msig:
        score += 1
    elif macd < 0 and macd < msig:
        score -= 1

    # RSI状态 (+/-0.5~1分)
    if 40 <= rsi14 <= 65:
        score += 0.5
    elif rsi14 > 80:
        score -= 1.0
    elif rsi14 < 25:
        score += 0.0   # 极度超卖，中性

    # 量比 (+/-1分)
    if not np.isnan(vol_ratio):
        if vol_ratio > 1.5:
            score += 1
        elif vol_ratio < 0.5:
            score -= 0.5

    # MACD柱放大（趋势加速）
    if "macd_hist" in df.columns and len(df) >= 3:
        h1 = float(df["macd_hist"].iloc[-1])
        h2 = float(df["macd_hist"].iloc[-2])
        if h1 > h2 > 0:
            score += 0.5
        elif h1 < h2 < 0:
            score -= 0.5

    # 全球市场联动 (+/-2分)
    if global_data:
        score += _global_score(global_data)

    return int(max(0, min(10, round(score))))


def _global_score(global_data: dict) -> float:
    """全球市场对A股的影响分值"""
    score = 0.0

    # 美股（权重最高）
    us_names = ["标普500", "纳斯达克", "道琼斯"]
    us_pcts  = [global_data[n]["change_pct"] for n in us_names
                if n in global_data and global_data[n].get("change_pct") is not None]
    if us_pcts:
        avg = np.mean(us_pcts)
        score += 1.0 if avg > 1 else (0.5 if avg > 0 else (-1.0 if avg < -1 else -0.5))

    # 港股
    for n in ["恒生指数", "恒生科技"]:
        if n in global_data and global_data[n].get("change_pct") is not None:
            c = global_data[n]["change_pct"]
            score += 0.25 if c > 0.5 else (-0.25 if c < -0.5 else 0)

    return score


# ══════════════════════════════════════════════════════════════════
# 仓位建议
# ══════════════════════════════════════════════════════════════════

def get_position_advice(score: int, signal: dict) -> dict:
    """根据行情强度评分与信号可信度，给出具体仓位建议"""
    sig  = signal.get("signal", "WATCH")
    conf = signal.get("confidence", "低")

    if sig in ("SELL", "STOP_LOSS"):
        return {"position": "空仓", "position_pct": 0,
                "advice": "立即清仓，空仓观望"}

    if sig == "WATCH":
        return {"position": "观望", "position_pct": 0,
                "advice": "信号不明确，暂不入场，继续观望"}

    # BUY / HOLD
    if score >= 7 and conf == "高":
        return {"position": "重仓", "position_pct": 70,
                "advice": "重仓持有（70%仓位）：行情强度高，信号可信度高"}
    elif score >= 5 and conf in ("高", "中"):
        return {"position": "中仓", "position_pct": 50,
                "advice": "中仓入场（50%仓位）：信号较明确，均衡风险"}
    else:
        return {"position": "轻仓", "position_pct": 30,
                "advice": "轻仓试探（30%仓位）：信号偏弱，严控仓位"}


# ══════════════════════════════════════════════════════════════════
# 止损止盈计算
# ══════════════════════════════════════════════════════════════════

def calculate_stop_levels(df: pd.DataFrame, signal: dict, params: dict) -> dict:
    """根据策略信号和当前价格，计算止损止盈点位与风险收益比"""
    if df.empty:
        return {}

    sig = signal.get("signal", "WATCH")
    if sig not in ("BUY", "HOLD"):
        return {}

    close = float(df.iloc[-1]["close"])
    ma60  = df["ma60"].iloc[-1] if "ma60" in df.columns else np.nan

    sl_pct = params.get("stop_loss_pct",   0.08)
    tp_pct = params.get("take_profit_pct", 0.15)

    # 止损：MA60或跌幅8%，取较高者（更保守）
    sl_by_pct = close * (1 - sl_pct)
    sl_by_ma  = float(ma60) * 0.99 if not pd.isna(ma60) else sl_by_pct
    stop_loss = max(sl_by_pct, sl_by_ma)

    take_profit = close * (1 + tp_pct)

    risk   = close - stop_loss
    reward = take_profit - close
    rr     = round(reward / risk, 2) if risk > 0 else 0

    return {
        "current_price":  round(close, 2),
        "stop_loss":      round(stop_loss, 2),
        "take_profit":    round(take_profit, 2),
        "stop_loss_pct":  round((close - stop_loss) / close * 100, 1),
        "take_profit_pct":round(tp_pct * 100, 1),
        "risk_reward":    rr,
        "stop_reason":    f"跌破MA60({ma60:.2f})或下跌超{sl_pct*100:.0f}%触发止损" if not pd.isna(ma60) else f"下跌超{sl_pct*100:.0f}%触发止损",
    }


# ══════════════════════════════════════════════════════════════════
# 全球市场联动文字分析
# ══════════════════════════════════════════════════════════════════

def get_global_linkage_text(global_data: dict) -> str:
    """生成全球市场联动分析文字"""
    if not global_data:
        return "暂无全球市场数据"

    lines = []

    # 美股
    us_chgs = [global_data[n]["change_pct"] for n in ["标普500", "纳斯达克", "道琼斯"]
               if n in global_data and global_data[n].get("change_pct") is not None]
    if us_chgs:
        avg = np.mean(us_chgs)
        sign = f"+{avg:.1f}%" if avg >= 0 else f"{avg:.1f}%"
        if avg > 1.5:
            lines.append(f"美股大涨({sign})，A股短期有望受提振，关注科技、消费板块")
        elif avg > 0.3:
            lines.append(f"美股小涨({sign})，对A股情绪有一定支撑")
        elif avg < -1.5:
            lines.append(f"⚠️ 美股大跌({sign})，A股需警惕回调风险，建议谨慎操作")
        elif avg < -0.3:
            lines.append(f"美股小跌({sign})，A股情绪受压，关注风险")
        else:
            lines.append(f"美股平稳({sign})，对A股影响中性")

    # 港股
    if "恒生指数" in global_data and global_data["恒生指数"].get("change_pct") is not None:
        hsi = global_data["恒生指数"]["change_pct"]
        sign = f"+{hsi:.1f}%" if hsi >= 0 else f"{hsi:.1f}%"
        if hsi > 1:
            lines.append(f"港股恒指上涨({sign})，南下资金有望带动A股蓝筹")
        elif hsi < -1:
            lines.append(f"港股恒指下跌({sign})，外资流出风险需关注")

    return "；".join(lines) if lines else "全球主要市场平稳，对A股影响中性"


# ──────────────────────────────────────────────────────────────────
# 内部辅助
# ──────────────────────────────────────────────────────────────────
def _watch(reason: str, confidence: str = "中", strategy: str = "观望") -> dict:
    return {"signal": "WATCH", "reason": reason, "confidence": confidence, "strategy": strategy}
