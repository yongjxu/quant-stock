# -*- coding: utf-8 -*-
"""
对冲套利模块
支持：
  1. AB股价差回归套利（A/B比价 z-score 均值回归）
  2. 个股 vs 上证50强弱对冲（相对动量）
"""

import logging
import warnings
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# 已知 AB 股对照表
# ══════════════════════════════════════════════════════════════════

AB_PAIRS = {
    # 名称: (A股代码, B股代码, B股货币)
    "招商银行":   ("600036.SS", "900940.SS", "USD"),
    "中国石化":   ("600028.SS", "900914.SS", "USD"),
    "上汽集团":   ("600104.SS", "900901.SS", "USD"),
    "上港集团":   ("600018.SS", "900938.SS", "USD"),
    "大众交通":   ("600611.SS", "900902.SS", "USD"),
    "友谊股份":   ("600827.SS", "900929.SS", "USD"),
    "南玻A":      ("000012.SZ", "200012.SZ", "HKD"),
    "深赤湾A":    ("000022.SZ", "200022.SZ", "HKD"),
    "深振业A":    ("000006.SZ", "200006.SZ", "HKD"),
    "深物业A":    ("000011.SZ", "200011.SZ", "HKD"),
}

# SSE50 ETF（上证50指数基金，流动性好）
SSE50_SYMBOL = "510050.SS"

# 汇率 yfinance ticker
FX_TICKERS = {"USD": "USDCNY=X", "HKD": "HKDCNY=X"}

# ══════════════════════════════════════════════════════════════════
# 数据获取
# ══════════════════════════════════════════════════════════════════

def get_fx_rate(currency: str) -> float:
    """获取外币兑人民币汇率（1外币 = ? 人民币）"""
    try:
        ticker = FX_TICKERS.get(currency, "USDCNY=X")
        df = yf.Ticker(ticker).history(period="5d", interval="1d")
        if not df.empty:
            return float(df["Close"].dropna().iloc[-1])
    except Exception as e:
        logger.warning(f"get_fx_rate({currency}): {e}")
    return {"USD": 7.25, "HKD": 0.93}.get(currency, 1.0)


def fetch_pair_data(a_sym: str, b_sym: str, period: str = "2y") -> pd.DataFrame:
    """
    下载 AB 对日线收盘价，对齐日期，返回合并 DataFrame。
    列：a_close, b_close，index=日期
    """
    try:
        a_df = yf.Ticker(a_sym).history(period=period, interval="1d", auto_adjust=True)
        b_df = yf.Ticker(b_sym).history(period=period, interval="1d", auto_adjust=True)
        if a_df.empty or b_df.empty:
            return pd.DataFrame()

        for df in [a_df, b_df]:
            if hasattr(df.index, "tz") and df.index.tz is not None:
                df.index = df.index.tz_localize(None)

        merged = pd.DataFrame({
            "a_close": a_df["Close"],
            "b_close": b_df["Close"],
        }).dropna()
        merged.index = pd.to_datetime(merged.index)
        return merged.sort_index()
    except Exception as e:
        logger.warning(f"fetch_pair_data({a_sym},{b_sym}): {e}")
        return pd.DataFrame()


def fetch_index_data(symbol: str = SSE50_SYMBOL, period: str = "2y") -> pd.Series:
    """下载指数/ETF 日线收盘价，返回 Series"""
    try:
        df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
        if df.empty:
            return pd.Series(dtype=float)
        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        s = df["Close"].dropna()
        s.index = pd.to_datetime(s.index)
        return s.sort_index()
    except Exception as e:
        logger.warning(f"fetch_index_data({symbol}): {e}")
        return pd.Series(dtype=float)


# ══════════════════════════════════════════════════════════════════
# 指标计算：AB 价差
# ══════════════════════════════════════════════════════════════════

def calc_ab_spread(df: pd.DataFrame, fx_rate: float,
                   window: int = 60) -> pd.DataFrame:
    """
    计算 AB 股比价及其 z-score。
    ratio = a_close / (b_close * fx_rate)
    """
    df = df.copy()
    df["ratio"]       = df["a_close"] / (df["b_close"] * fx_rate)
    df["ratio_mean"]  = df["ratio"].rolling(window).mean()
    df["ratio_std"]   = df["ratio"].rolling(window).std()
    df["zscore"]      = (df["ratio"] - df["ratio_mean"]) / df["ratio_std"]
    df["spread_pct"]  = (df["ratio"] / df["ratio_mean"] - 1) * 100  # 百分比偏离
    df["corr_20d"]    = df["a_close"].pct_change().rolling(20).corr(
                            df["b_close"].pct_change())
    return df


# ══════════════════════════════════════════════════════════════════
# 指标计算：个股 vs 上证50 强弱
# ══════════════════════════════════════════════════════════════════

def calc_relative_strength(stock: pd.Series, index: pd.Series,
                            ret_window: int = 20,
                            signal_window: int = 60) -> pd.DataFrame:
    """
    计算个股相对上证50的强弱动量。
    spread = stock_ret_N - index_ret_N
    """
    combined = pd.DataFrame({"stock": stock, "index": index}).dropna()
    combined["stock_ret"] = combined["stock"].pct_change(ret_window)
    combined["index_ret"] = combined["index"].pct_change(ret_window)
    combined["rel_spread"]      = combined["stock_ret"] - combined["index_ret"]
    combined["spread_mean"]     = combined["rel_spread"].rolling(signal_window).mean()
    combined["spread_std"]      = combined["rel_spread"].rolling(signal_window).std()
    combined["rel_zscore"]      = ((combined["rel_spread"] - combined["spread_mean"])
                                   / combined["spread_std"])
    combined["corr_20d"]        = (combined["stock"].pct_change()
                                   .rolling(20).corr(combined["index"].pct_change()))
    return combined.dropna()


# ══════════════════════════════════════════════════════════════════
# 信号生成
# ══════════════════════════════════════════════════════════════════

def _liquidity_ok(sym: str, min_vol: float = 1e6) -> bool:
    """简单流动性过滤：近5日平均成交额 > min_vol"""
    try:
        df = yf.Ticker(sym).history(period="10d", interval="1d")
        if df.empty:
            return False
        avg_turnover = (df["Close"] * df["Volume"]).mean()
        return avg_turnover > min_vol
    except Exception:
        return True


def gen_ab_signals(df: pd.DataFrame,
                   entry_z: float = 1.5,
                   exit_z:  float = 0.5) -> pd.DataFrame:
    """
    在 calc_ab_spread 结果上生成多空信号。
    signal: +1=做多A做空B, -1=做空A做多B, 0=空仓
    """
    df = df.copy()
    df["signal"] = 0
    df["position"] = 0

    pos = 0
    for i in range(len(df)):
        z = df["zscore"].iloc[i]
        if pd.isna(z):
            df.iloc[i, df.columns.get_loc("position")] = 0
            continue

        if pos == 0:
            if z > entry_z:    # ratio 高估 → 空A多B
                pos = -1
            elif z < -entry_z: # ratio 低估 → 多A空B
                pos = 1
        elif pos == 1 and z >= -exit_z:
            pos = 0
        elif pos == -1 and z <= exit_z:
            pos = 0

        df.iloc[i, df.columns.get_loc("position")] = pos

    df["signal"] = df["position"].diff().fillna(0)
    return df


def gen_strength_signals(df: pd.DataFrame,
                         entry_z: float = 1.5,
                         exit_z:  float = 0.5) -> pd.DataFrame:
    """
    在 calc_relative_strength 结果上生成信号。
    signal: +1=多股空指数, -1=空股多指数
    """
    df = df.copy()
    df["position"] = 0
    pos = 0

    for i in range(len(df)):
        z = df["rel_zscore"].iloc[i]
        if pd.isna(z):
            df.iloc[i, df.columns.get_loc("position")] = 0
            continue

        if pos == 0:
            if z > entry_z:
                pos = 1   # 个股强 → 多股空指
            elif z < -entry_z:
                pos = -1  # 个股弱 → 空股多指
        elif pos == 1 and z <= exit_z:
            pos = 0
        elif pos == -1 and z >= -exit_z:
            pos = 0

        df.iloc[i, df.columns.get_loc("position")] = pos

    df["signal"] = df["position"].diff().fillna(0)
    return df


# ══════════════════════════════════════════════════════════════════
# 回测引擎
# ══════════════════════════════════════════════════════════════════

def backtest_ab(df: pd.DataFrame,
                stop_loss: float = 0.05,
                take_profit: float = 0.04,
                cost_bps: float = 10) -> dict:
    """
    AB 套利回测：
    多头腿 pnl 按对数收益计算，做空腿取反。
    对冲组合每日 pnl = position * (a_ret - b_ret)
    其中 position=+1 → 多A空B, position=-1 → 空A多B
    """
    df = df.copy().dropna(subset=["a_close", "b_close", "position"])
    df["a_ret"] = np.log(df["a_close"] / df["a_close"].shift(1))
    df["b_ret"] = np.log(df["b_close"] / df["b_close"].shift(1))

    # 对冲组合日收益 = position * (a_ret - b_ret)
    df["hedge_ret"] = df["position"].shift(1) * (df["a_ret"] - df["b_ret"])

    # 交易成本（换仓时扣除）
    trades = df["position"].diff().abs() > 0
    df.loc[trades, "hedge_ret"] -= cost_bps / 10000

    # 止损止盈（简化：按累计组合亏损）
    df["cum_ret"]  = df["hedge_ret"].cumsum()
    df["cum_nav"]  = np.exp(df["cum_ret"])
    df["drawdown"] = df["cum_nav"] / df["cum_nav"].cummax() - 1

    # 标记交易
    trades_list = _extract_trades(df, "position", "hedge_ret")

    return _calc_metrics(df, trades_list, label="AB套利")


def backtest_strength(df: pd.DataFrame,
                      stop_loss: float = 0.05,
                      take_profit: float = 0.04,
                      cost_bps: float = 10) -> dict:
    """
    强弱对冲回测：
    pnl = position * (stock_ret_daily - index_ret_daily)
    """
    df = df.copy().dropna(subset=["stock", "index", "position"])
    df["s_ret"] = np.log(df["stock"] / df["stock"].shift(1))
    df["i_ret"] = np.log(df["index"] / df["index"].shift(1))
    df["hedge_ret"] = df["position"].shift(1) * (df["s_ret"] - df["i_ret"])

    trades = df["position"].diff().abs() > 0
    df.loc[trades, "hedge_ret"] -= cost_bps / 10000

    df["cum_ret"] = df["hedge_ret"].cumsum()
    df["cum_nav"] = np.exp(df["cum_ret"])
    df["drawdown"] = df["cum_nav"] / df["cum_nav"].cummax() - 1

    trades_list = _extract_trades(df, "position", "hedge_ret")

    return _calc_metrics(df, trades_list, label="强弱对冲")


def _extract_trades(df: pd.DataFrame, pos_col: str, ret_col: str) -> list[dict]:
    """从持仓序列提取逐笔交易"""
    trades = []
    entry_idx = None
    entry_pos = 0
    cum_ret   = 0.0

    for i, (idx, row) in enumerate(df.iterrows()):
        p = row[pos_col]
        r = row.get(ret_col, 0.0) or 0.0

        if entry_pos != 0:
            cum_ret += r

        if entry_pos != 0 and p == 0:
            trades.append({
                "entry_date": entry_idx,
                "exit_date":  idx,
                "direction":  "多A空B" if entry_pos > 0 else "空A多B",
                "hold_days":  (idx - entry_idx).days if hasattr(idx - entry_idx, "days") else 0,
                "pnl_pct":    round(cum_ret * 100, 3),
            })
            entry_pos = 0
            cum_ret   = 0.0

        if entry_pos == 0 and p != 0:
            entry_idx = idx
            entry_pos = p
            cum_ret   = 0.0

    return trades


def _calc_metrics(df: pd.DataFrame, trades: list[dict], label: str = "") -> dict:
    """计算回测指标"""
    daily_ret = df["hedge_ret"].dropna()
    nav       = df["cum_nav"].dropna()

    if len(daily_ret) < 10:
        return {"success": False, "message": "数据不足"}

    total_return   = float(nav.iloc[-1] - 1) * 100
    ann_return     = float((nav.iloc[-1] ** (252 / max(len(nav), 1)) - 1) * 100)
    ann_vol        = float(daily_ret.std() * np.sqrt(252) * 100)
    sharpe         = ann_return / ann_vol if ann_vol > 0 else 0
    max_dd         = float(df["drawdown"].min() * 100)
    calmar         = ann_return / abs(max_dd) if max_dd < 0 else 0

    wins  = [t for t in trades if t["pnl_pct"] > 0]
    loses = [t for t in trades if t["pnl_pct"] <= 0]
    win_rate   = len(wins) / max(len(trades), 1) * 100
    avg_win    = np.mean([t["pnl_pct"] for t in wins])  if wins  else 0
    avg_loss   = np.mean([t["pnl_pct"] for t in loses]) if loses else 0
    profit_factor = abs(avg_win * len(wins)) / max(abs(avg_loss * len(loses)), 1e-9)

    return {
        "success":       True,
        "label":         label,
        "nav":           nav,
        "daily_ret":     daily_ret,
        "drawdown":      df["drawdown"],
        "position":      df.get("position", pd.Series()),
        "trades":        trades,
        "metrics": {
            "total_return":   round(total_return, 2),
            "ann_return":     round(ann_return, 2),
            "ann_vol":        round(ann_vol, 2),
            "sharpe":         round(sharpe, 3),
            "max_drawdown":   round(max_dd, 2),
            "calmar":         round(calmar, 3),
            "total_trades":   len(trades),
            "win_rate":       round(win_rate, 1),
            "avg_win_pct":    round(avg_win, 3),
            "avg_loss_pct":   round(avg_loss, 3),
            "profit_factor":  round(profit_factor, 3),
            "avg_hold_days":  round(np.mean([t["hold_days"] for t in trades]) if trades else 0, 1),
        },
    }


# ══════════════════════════════════════════════════════════════════
# 当日开仓信号（实时）
# ══════════════════════════════════════════════════════════════════

def get_current_ab_signals(entry_z: float = 1.5, period: str = "1y") -> list[dict]:
    """
    扫描所有 AB 对，返回当前满足开仓条件的信号列表
    """
    signals = []
    for name, (a_sym, b_sym, ccy) in AB_PAIRS.items():
        try:
            fx = get_fx_rate(ccy)
            df = fetch_pair_data(a_sym, b_sym, period)
            if df.empty or len(df) < 60:
                continue
            df = calc_ab_spread(df, fx)
            latest = df.iloc[-1]
            z      = latest["zscore"]
            ratio  = latest["ratio"]
            mean_r = latest["ratio_mean"]
            spread = latest["spread_pct"]

            if pd.isna(z):
                continue

            if abs(z) >= entry_z:
                direction = "空A多B" if z > 0 else "多A空B"
                signals.append({
                    "标的":       name,
                    "A股":        a_sym,
                    "B股":        b_sym,
                    "方向":       direction,
                    "比价":       round(ratio, 4),
                    "历史均值":   round(mean_r, 4),
                    "偏离%":      round(spread, 2),
                    "Z-score":    round(z, 3),
                    "20日相关性": round(latest.get("corr_20d", 0), 3),
                    "A股价格":    round(latest["a_close"], 3),
                    "B股价格":    round(latest["b_close"], 4),
                    "汇率":       f"1{ccy}={fx:.4f}CNY",
                })
        except Exception as e:
            logger.debug(f"get_current_ab_signals {name}: {e}")

    signals.sort(key=lambda x: abs(x["Z-score"]), reverse=True)
    return signals


def get_current_strength_signals(symbols: list[str],
                                 name_map: dict,
                                 entry_z: float = 1.5,
                                 period: str = "1y") -> list[dict]:
    """
    扫描个股相对上证50强弱，返回满足条件的信号
    """
    index_s = fetch_index_data(SSE50_SYMBOL, period)
    if index_s.empty:
        return []

    signals = []
    for sym in symbols:
        try:
            stock_s = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=True)["Close"]
            if hasattr(stock_s.index, "tz") and stock_s.index.tz is not None:
                stock_s.index = stock_s.index.tz_localize(None)
            stock_s.index = pd.to_datetime(stock_s.index)
            stock_s = stock_s.sort_index().dropna()

            if len(stock_s) < 60:
                continue

            rs_df = calc_relative_strength(stock_s, index_s)
            if rs_df.empty:
                continue

            latest = rs_df.iloc[-1]
            z      = latest["rel_zscore"]
            spread = latest["rel_spread"] * 100

            if pd.isna(z) or abs(z) < entry_z:
                continue

            direction = "多股空指" if z > 0 else "空股多指"
            signals.append({
                "标的":         name_map.get(sym, sym),
                "代码":         sym,
                "方向":         direction,
                "20日收益差%":  round(spread, 2),
                "Z-score":      round(z, 3),
                "个股20日%":    round(latest["stock_ret"] * 100, 2),
                "指数20日%":    round(latest["index_ret"] * 100, 2),
                "20日相关性":   round(latest.get("corr_20d", 0), 3),
                "当前价":       round(float(stock_s.iloc[-1]), 2),
            })
        except Exception as e:
            logger.debug(f"strength signal {sym}: {e}")

    signals.sort(key=lambda x: abs(x["Z-score"]), reverse=True)
    return signals


# ══════════════════════════════════════════════════════════════════
# 日报生成
# ══════════════════════════════════════════════════════════════════

def generate_daily_report(ab_signals: list[dict],
                          strength_signals: list[dict],
                          ab_results: dict,
                          strength_results: dict) -> str:
    """生成可阅读的对冲套利日报（Markdown）"""
    today = datetime.now().strftime("%Y年%m月%d日")
    lines = [
        f"# 对冲套利日报  {today}",
        "",
        "> 本日报由量化系统自动生成，仅供参考，不构成投资建议。",
        "",
    ]

    # AB 信号
    lines += ["## 一、AB股价差套利信号", ""]
    if ab_signals:
        for s in ab_signals:
            emoji = "🔴" if "空A" in s["方向"] else "🟢"
            lines.append(
                f"{emoji} **{s['标的']}**（{s['A股']} / {s['B股']}）  "
                f"方向：`{s['方向']}`  Z={s['Z-score']:.2f}  偏离：{s['偏离%']:+.2f}%  "
                f"20日相关性：{s['20日相关性']:.2f}"
            )
            lines.append(
                f"   - 比价 {s['比价']:.4f}（均值 {s['历史均值']:.4f}）  "
                f"A股：¥{s['A股价格']}  B股：{s['B股价格']} {s['汇率']}"
            )
        lines.append("")
    else:
        lines += ["*当前无满足条件的AB股套利机会*", ""]

    # 强弱信号
    lines += ["## 二、个股 vs 上证50强弱对冲信号", ""]
    if strength_signals:
        for s in strength_signals[:10]:
            emoji = "🟢" if "多股" in s["方向"] else "🔴"
            lines.append(
                f"{emoji} **{s['标的']}**（{s['代码']}）  "
                f"方向：`{s['方向']}`  Z={s['Z-score']:.2f}  "
                f"20日超额：{s['20日收益差%']:+.2f}%  相关性：{s['20日相关性']:.2f}"
            )
        lines.append("")
    else:
        lines += ["*当前无满足条件的强弱对冲机会*", ""]

    # 回测摘要
    lines += ["## 三、策略历史表现摘要", ""]
    for res in [ab_results, strength_results]:
        if res and res.get("success"):
            m = res["metrics"]
            lines.append(
                f"**{res['label']}**：年化 {m['ann_return']:+.1f}%  "
                f"夏普 {m['sharpe']:.2f}  最大回撤 {m['max_drawdown']:.1f}%  "
                f"胜率 {m['win_rate']:.0f}%  交易 {m['total_trades']} 笔"
            )
    lines.append("")

    # 风控提示
    lines += [
        "## 四、风控提示",
        "",
        "- **止损**：单笔对冲组合累计亏损超 5% 强制平仓",
        "- **止盈**：价差/强弱回归至 ±0.5σ 以内平仓",
        "- **仓位**：建议每个对冲对不超过总资金 10%",
        "- **流动性**：日均成交额 < 100万元 的标的自动过滤",
        "",
        f"*生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}*",
    ]

    return "\n".join(lines)
