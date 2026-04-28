# -*- coding: utf-8 -*-
"""
回测模块
对五种核心交易策略进行历史回测，计算收益率、胜率、最大回撤、夏普比等关键指标
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def run_backtest(df: pd.DataFrame, params: dict,
                 start_date: str = None, end_date: str = None) -> dict:
    """
    运行策略回测

    参数
    ────
    df          : 已含技术指标的日线 DataFrame
    params      : 策略参数字典
    start_date  : 回测开始日期（如 "2024-01-01"），None 表示使用全部数据
    end_date    : 回测结束日期

    返回
    ────
    {
        "success":          True/False,
        "trades":           交易记录列表,
        "metrics":          绩效指标字典,
        "equity_curve":     净值序列 (pd.Series),
        "buy_hold_return":  同期买入持有收益率,
        "start_date":       str,
        "end_date":         str,
    }
    """
    if df.empty or len(df) < 60:
        return {"success": False, "message": "数据不足（需要 ≥60 条）"}

    # 过滤日期
    bdf = df.copy()
    if start_date:
        bdf = bdf[bdf.index >= pd.Timestamp(start_date)]
    if end_date:
        bdf = bdf[bdf.index <= pd.Timestamp(end_date)]

    if len(bdf) < 20:
        return {"success": False, "message": "指定日期范围内数据不足"}

    try:
        from modules.indicators import calculate_all_indicators
        from modules.strategy   import detect_market_type, generate_signal

        bdf = calculate_all_indicators(bdf)

        WARMUP   = 60            # 预热期（建立指标）
        capital0 = 100_000.0     # 初始资金
        cash     = capital0

        position    = 0          # 0=空仓, 1=持仓
        entry_price = 0.0
        entry_date  = None
        shares      = 0.0

        trades        = []
        equity_values = []
        equity_dates  = []

        for i in range(WARMUP, len(bdf)):
            sub     = bdf.iloc[:i + 1]
            latest  = sub.iloc[-1]
            price   = float(latest["close"])
            date    = sub.index[-1]

            # 计算当前净值
            equity = cash + shares * price if position == 1 else cash
            equity_values.append(equity)
            equity_dates.append(date)

            mtype  = detect_market_type(sub, params)
            signal = generate_signal(sub, mtype, params)
            sig    = signal.get("signal", "WATCH")

            # ── 开仓 ──────────────────────────────────
            if position == 0 and sig == "BUY":
                shares      = cash / price
                entry_price = price
                entry_date  = date
                position    = 1

            # ── 平仓（策略卖出 / 止损止盈） ────────────
            elif position == 1:
                # 止损：跌破买入价 stop_loss_pct
                sl_price = entry_price * (1 - params.get("stop_loss_pct", 0.08))
                # 止盈：涨超 take_profit_pct
                tp_price = entry_price * (1 + params.get("take_profit_pct", 0.15))

                exit_reason = None
                exit_price  = price

                if price <= sl_price:
                    exit_reason = "触发止损"
                    sig = "STOP_LOSS"
                elif price >= tp_price:
                    exit_reason = "触发止盈"
                    sig = "TAKE_PROFIT"
                elif sig in ("SELL", "STOP_LOSS"):
                    exit_reason = signal.get("reason", "策略卖出信号")

                if exit_reason:
                    profit_pct = (exit_price - entry_price) / entry_price * 100
                    profit_amt = shares * (exit_price - entry_price)
                    cash      += shares * exit_price
                    shares     = 0.0
                    position   = 0

                    trades.append({
                        "entry_date":   entry_date,
                        "entry_price":  round(entry_price, 2),
                        "exit_date":    date,
                        "exit_price":   round(exit_price, 2),
                        "profit_pct":   round(profit_pct, 2),
                        "profit_amount":round(profit_amt, 2),
                        "signal":       sig,
                        "reason":       exit_reason,
                    })

        # 若收盘时仍持仓，以最后收盘价平仓
        if position == 1:
            last_price = float(bdf.iloc[-1]["close"])
            profit_pct = (last_price - entry_price) / entry_price * 100
            profit_amt = shares * (last_price - entry_price)
            cash      += shares * last_price
            trades.append({
                "entry_date":   entry_date,
                "entry_price":  round(entry_price, 2),
                "exit_date":    bdf.index[-1],
                "exit_price":   round(last_price, 2),
                "profit_pct":   round(profit_pct, 2),
                "profit_amount":round(profit_amt, 2),
                "signal":       "HOLD",
                "reason":       "回测结束强制平仓",
            })

        equity_curve  = pd.Series(equity_values, index=equity_dates)
        metrics       = _calc_metrics(trades, equity_values, capital0)

        # 买入持有基准（以回测实际起始价为基准）
        bt_start_idx = min(WARMUP, len(bdf) - 1)
        bh_start = float(bdf["close"].iloc[bt_start_idx])
        bh_end   = float(bdf["close"].iloc[-1])
        bh_return = (bh_end - bh_start) / bh_start * 100 if bh_start > 0 else 0

        actual_start = bdf.index[bt_start_idx].strftime("%Y-%m-%d")

        return {
            "success":         True,
            "trades":          trades,
            "metrics":         metrics,
            "equity_curve":    equity_curve,
            "buy_hold_return": round(bh_return, 2),
            "start_date":      actual_start,
            "end_date":        bdf.index[-1].strftime("%Y-%m-%d"),
            "total_days":      len(bdf) - WARMUP,
        }

    except Exception as e:
        logger.error(f"回测异常: {e}", exc_info=True)
        return {"success": False, "message": str(e)}


# ══════════════════════════════════════════════════════════════════
# 绩效指标计算
# ══════════════════════════════════════════════════════════════════

def _calc_metrics(trades: list, equity_values: list, capital0: float) -> dict:
    if not trades:
        return {
            "total_trades": 0, "winning_trades": 0, "losing_trades": 0,
            "win_rate": 0, "total_return": 0, "max_drawdown": 0,
            "sharpe_ratio": 0, "avg_profit": 0, "avg_loss": 0,
            "profit_factor": 0, "final_value": capital0,
        }

    wins  = [t for t in trades if t["profit_pct"] > 0]
    loses = [t for t in trades if t["profit_pct"] <= 0]

    total_return  = (equity_values[-1] - capital0) / capital0 * 100 if equity_values else 0
    max_drawdown  = _max_drawdown(equity_values)

    avg_profit = float(np.mean([t["profit_pct"] for t in wins]))  if wins  else 0
    avg_loss   = float(np.mean([t["profit_pct"] for t in loses])) if loses else 0

    gross_profit = sum(t["profit_amount"] for t in wins  if t["profit_amount"] > 0)
    gross_loss   = abs(sum(t["profit_amount"] for t in loses if t["profit_amount"] < 0))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf")

    sharpe = _sharpe(equity_values)

    return {
        "total_trades":   len(trades),
        "winning_trades": len(wins),
        "losing_trades":  len(loses),
        "win_rate":       round(len(wins) / len(trades) * 100, 1),
        "total_return":   round(total_return, 2),
        "max_drawdown":   round(max_drawdown, 2),
        "sharpe_ratio":   round(sharpe, 2),
        "avg_profit":     round(avg_profit, 2),
        "avg_loss":       round(avg_loss, 2),
        "profit_factor":  profit_factor,
        "final_value":    round(equity_values[-1], 2) if equity_values else capital0,
    }


def _max_drawdown(values: list) -> float:
    if not values:
        return 0.0
    arr   = np.array(values)
    peaks = np.maximum.accumulate(arr)
    dd    = (arr - peaks) / peaks * 100
    return float(abs(dd.min()))


def _sharpe(values: list, rf_annual: float = 0.03) -> float:
    if len(values) < 2:
        return 0.0
    rets = pd.Series(values).pct_change().dropna()
    if rets.std() == 0:
        return 0.0
    annual_ret = rets.mean() * 252
    annual_std = rets.std() * np.sqrt(252)
    return float((annual_ret - rf_annual) / annual_std)


# ══════════════════════════════════════════════════════════════════
# 1日涨超2%信号回测
# ══════════════════════════════════════════════════════════════════

def backtest_next_day_signal(
    symbol: str,
    df: pd.DataFrame,
    threshold: float = 0.55,
    macro_data: dict = None,
    intraday_df: pd.DataFrame = None,
) -> dict:
    """
    回测「明日涨超2%」ML 信号。

    策略逻辑：
      当日收盘前模型预测明日涨超2%的概率 >= threshold，
      以当日收盘价买入，次日收盘价卖出（持有1天）。

    参数
    ────
    symbol      : 股票代码
    df          : 含技术指标的日线 DataFrame（全量历史）
    threshold   : 触发买入的概率阈值（默认0.55）
    macro_data  : 宏观因子字典（可为 None，使用0填充）
    intraday_df : 5分线聚合特征（可为 None）

    返回
    ────
    {
        "success": True/False,
        "trades":  交易记录列表,
        "metrics": 绩效指标,
        "equity_curve": pd.Series,
        "prob_series":  每日预测概率 pd.Series,
        "buy_hold_return": float,
        "oos_start": str,  # OOS 起始日期
        "threshold": float,
    }
    """
    if df is None or len(df) < 100:
        return {"success": False, "message": "数据不足（需要 ≥100 条）"}

    try:
        from modules.ml_model import QuantMLModel, prepare_features, _make_binary_label

        model = QuantMLModel(symbol)
        if not model._load():
            return {"success": False, "message": "模型未训练，请先运行批量训练"}

        if model.lgb1d is None:
            return {"success": False, "message": "1日二分类模型未训练，请重新训练"}

        from modules.indicators import calculate_all_indicators
        df = calculate_all_indicators(df.copy())

        X = prepare_features(df, macro_data=macro_data, intraday_df=intraday_df)
        if X.empty:
            return {"success": False, "message": "特征提取失败"}

        # 对齐特征列（补充训练时有但当前无的列）
        for c in model.feat_names:
            if c not in X.columns:
                X[c] = 0.0
        intra_present = [c for c in X.columns if c.startswith("intra_")]
        X = X[model.feat_names].copy()
        if intra_present:
            X[intra_present] = X[intra_present].fillna(0.0)
        X = X.fillna(0.0)

        Xs = model.scaler.transform(X.values)

        # 计算每日预测概率
        w = model.WEIGHTS
        p_lgb = model.lgb1d.predict_proba(Xs)[:, 1]
        p_xgb = model.xgb1d.predict_proba(Xs)[:, 1]
        p_lr  = model.lr1d.predict_proba(Xs)[:, 1]
        prob  = p_lgb * w["lgb"] + p_xgb * w["xgb"] + p_lr * w["lr"]

        prob_series = pd.Series(prob, index=X.index, name="next_day_up_prob")

        # OOS 区间：后20%
        n        = len(X)
        oos_start_idx = int(n * 0.80)
        oos_idx  = X.index[oos_start_idx:]
        oos_prob = prob_series.loc[oos_idx]

        # 对齐到日线收盘价
        close = df["close"].reindex(X.index)

        # 模拟逐日信号（买入=当日收盘，卖出=次日收盘）
        capital0 = 100_000.0
        cash     = capital0
        equity_values, equity_dates = [], []
        trades = []

        for i, date in enumerate(oos_idx):
            # 当日净值（空仓时 = cash）
            equity_values.append(cash)
            equity_dates.append(date)

            p = float(oos_prob.loc[date])
            if p < threshold:
                continue

            buy_price_idx = X.index.get_loc(date)
            if buy_price_idx + 1 >= len(close):
                continue  # 最后一天无次日数据

            buy_price  = float(close.iloc[buy_price_idx])
            sell_date  = X.index[buy_price_idx + 1]
            sell_price = float(close.iloc[buy_price_idx + 1])

            if buy_price <= 0 or sell_price <= 0:
                continue

            shares      = cash / buy_price
            trade_value = shares * sell_price
            ret_pct     = (sell_price - buy_price) / buy_price * 100
            profit_amt  = trade_value - cash
            cash        = trade_value

            # 更新次日净值
            if i + 1 < len(oos_idx):
                equity_values[-1] = cash  # 当日已更新

            trades.append({
                "entry_date":    date.strftime("%Y-%m-%d"),
                "entry_price":   round(buy_price, 2),
                "exit_date":     sell_date.strftime("%Y-%m-%d"),
                "exit_price":    round(sell_price, 2),
                "prob":          round(p, 4),
                "ret_pct":       round(ret_pct, 2),
                "profit_amount": round(profit_amt, 2),
                "win":           ret_pct > 0,
            })

        equity_curve = pd.Series(equity_values, index=equity_dates)

        # 胜率等指标
        wins  = [t for t in trades if t["win"]]
        loses = [t for t in trades if not t["win"]]
        total_return = (cash - capital0) / capital0 * 100

        # 基准：OOS 期间买入持有
        bh_start = float(close.loc[oos_idx[0]])
        bh_end   = float(close.loc[oos_idx[-1]])
        bh_return = (bh_end - bh_start) / bh_start * 100 if bh_start > 0 else 0

        metrics = {
            "total_trades":   len(trades),
            "winning_trades": len(wins),
            "losing_trades":  len(loses),
            "win_rate":       round(len(wins) / len(trades) * 100, 1) if trades else 0,
            "total_return":   round(total_return, 2),
            "avg_win_pct":    round(float(np.mean([t["ret_pct"] for t in wins])),  2) if wins  else 0,
            "avg_loss_pct":   round(float(np.mean([t["ret_pct"] for t in loses])), 2) if loses else 0,
            "max_drawdown":   round(_max_drawdown(equity_values), 2),
            "sharpe_ratio":   round(_sharpe(equity_values), 2),
            "profit_factor":  round(
                sum(t["ret_pct"] for t in wins) / abs(sum(t["ret_pct"] for t in loses)), 2
            ) if loses and any(t["ret_pct"] < 0 for t in loses) else float("inf"),
            "avg_prob":       round(float(np.mean([t["prob"] for t in trades])), 4) if trades else 0,
            "signal_days":    len(trades),
            "total_oos_days": len(oos_idx),
            "signal_rate":    round(len(trades) / len(oos_idx) * 100, 1) if len(oos_idx) > 0 else 0,
        }

        return {
            "success":         True,
            "trades":          trades,
            "metrics":         metrics,
            "equity_curve":    equity_curve,
            "prob_series":     prob_series,
            "buy_hold_return": round(bh_return, 2),
            "oos_start":       oos_idx[0].strftime("%Y-%m-%d"),
            "oos_end":         oos_idx[-1].strftime("%Y-%m-%d"),
            "threshold":       threshold,
        }

    except Exception as e:
        logger.error(f"[{symbol}] 1日信号回测异常: {e}", exc_info=True)
        return {"success": False, "message": str(e)}


# ══════════════════════════════════════════════════════════════════
# 组合策略：行情过滤 + 动态持有（1日信号增强版）
# ══════════════════════════════════════════════════════════════════

def backtest_adaptive_signal(
    symbol: str,
    df: pd.DataFrame,
    entry_threshold: float = 0.55,
    exit_threshold:  float = 0.48,
    bull_filter_pct: float = 0.08,
    stop_loss_pct:   float = 0.04,
    take_profit_pct: float = 0.08,
    macro_data:      dict  = None,
    intraday_df:     pd.DataFrame = None,
) -> dict:
    """
    组合策略回测：行情过滤 × 动态持有 × 止盈止损

    策略逻辑
    ────────
    1. 行情过滤（牛市不入场）
       若个股20日收益率 > bull_filter_pct，视为强势上涨，当日不建仓。
       避免在已经大涨的票上追高买入，只在震荡/弱势时出手。

    2. 动态持有（不强制次日卖出）
       满足建仓条件后买入，次日收盘再判断：
         - 概率 >= exit_threshold → 继续持有（不卖）
         - 概率 <  exit_threshold → 卖出
       这样在连续强信号时自动延长持有期，捕获多日行情。

    3. 止盈止损
       持仓期间每日检查，触发则强制平仓，控制单笔最大风险。

    参数
    ────
    entry_threshold : 建仓概率门槛（默认0.55）
    exit_threshold  : 持有/离场概率分界（默认0.48）
    bull_filter_pct : 20日收益率超过此值视为强牛不入场（默认0.08=8%）
    stop_loss_pct   : 止损比例（默认0.04=4%）
    take_profit_pct : 止盈比例（默认0.08=8%）
    """
    if df is None or len(df) < 100:
        return {"success": False, "message": "数据不足（需要 ≥100 条）"}

    try:
        from modules.ml_model import QuantMLModel, prepare_features

        model = QuantMLModel(symbol)
        if not model._load():
            return {"success": False, "message": "模型未训练"}
        if model.lgb1d is None:
            return {"success": False, "message": "1日模型未训练"}

        from modules.indicators import calculate_all_indicators
        df = calculate_all_indicators(df.copy())

        X = prepare_features(df, macro_data=macro_data, intraday_df=intraday_df)
        if X.empty:
            return {"success": False, "message": "特征提取失败"}

        for c in model.feat_names:
            if c not in X.columns:
                X[c] = 0.0
        intra_cols = [c for c in X.columns if c.startswith("intra_")]
        X = X[model.feat_names].copy()
        if intra_cols:
            X[intra_cols] = X[intra_cols].fillna(0.0)
        X = X.fillna(0.0)

        Xs = model.scaler.transform(X.values)
        w  = model.WEIGHTS
        prob = (model.lgb1d.predict_proba(Xs)[:, 1] * w["lgb"] +
                model.xgb1d.predict_proba(Xs)[:, 1] * w["xgb"] +
                model.lr1d.predict_proba(Xs)[:, 1]  * w["lr"])

        prob_series = pd.Series(prob, index=X.index)
        close       = df["close"].reindex(X.index)

        # 20日收益率（行情强弱判断）
        ret20 = close.pct_change(20)

        # OOS 后20%
        n             = len(X)
        oos_start_idx = int(n * 0.80)
        oos_idx       = X.index[oos_start_idx:]

        capital0 = 100_000.0
        cash     = capital0
        position = 0          # 0=空仓 1=持仓
        entry_price = 0.0
        entry_date  = None
        shares      = 0.0

        equity_values, equity_dates = [], []
        trades = []

        for date in oos_idx:
            loc       = X.index.get_loc(date)
            price     = float(close.iloc[loc])
            p         = float(prob_series.loc[date])
            r20       = float(ret20.iloc[loc]) if not pd.isna(ret20.iloc[loc]) else 0.0
            is_bull   = r20 > bull_filter_pct

            # 当日净值
            cur_equity = cash + shares * price if position == 1 else cash
            equity_values.append(cur_equity)
            equity_dates.append(date)

            if position == 1:
                # 检查止盈止损
                sl_price = entry_price * (1 - stop_loss_pct)
                tp_price = entry_price * (1 + take_profit_pct)
                exit_reason = None
                if price <= sl_price:
                    exit_reason = "止损"
                elif price >= tp_price:
                    exit_reason = "止盈"
                elif p < exit_threshold:
                    exit_reason = "信号退出"

                if exit_reason:
                    ret_pct    = (price - entry_price) / entry_price * 100
                    profit_amt = shares * (price - entry_price)
                    cash       = shares * price
                    shares     = 0.0
                    position   = 0
                    trades.append({
                        "entry_date":    entry_date.strftime("%Y-%m-%d"),
                        "entry_price":   round(entry_price, 2),
                        "exit_date":     date.strftime("%Y-%m-%d"),
                        "exit_price":    round(price, 2),
                        "hold_days":     (date - entry_date).days,
                        "prob_entry":    round(float(prob_series.loc[entry_date]), 4),
                        "prob_exit":     round(p, 4),
                        "ret_pct":       round(ret_pct, 2),
                        "profit_amount": round(profit_amt, 2),
                        "exit_reason":   exit_reason,
                        "win":           ret_pct > 0,
                    })
                # 否则继续持有（不操作）

            elif position == 0:
                # 建仓条件：概率达标 + 非强牛市 + 有次日数据
                if p >= entry_threshold and not is_bull and loc + 1 < len(close):
                    shares      = cash / price
                    entry_price = price
                    entry_date  = date
                    position    = 1

        # 强制平仓（OOS 结束）
        if position == 1:
            last_price = float(close.iloc[-1])
            ret_pct    = (last_price - entry_price) / entry_price * 100
            cash       = shares * last_price
            trades.append({
                "entry_date":    entry_date.strftime("%Y-%m-%d"),
                "entry_price":   round(entry_price, 2),
                "exit_date":     oos_idx[-1].strftime("%Y-%m-%d"),
                "exit_price":    round(last_price, 2),
                "hold_days":     (oos_idx[-1] - entry_date).days,
                "prob_entry":    round(float(prob_series.loc[entry_date]), 4),
                "prob_exit":     None,
                "ret_pct":       round(ret_pct, 2),
                "profit_amount": round(shares * (last_price - entry_price), 2),
                "exit_reason":   "回测结束",
                "win":           ret_pct > 0,
            })

        equity_curve = pd.Series(equity_values, index=equity_dates)

        wins  = [t for t in trades if t["win"]]
        loses = [t for t in trades if not t["win"]]
        total_return = (cash - capital0) / capital0 * 100

        bh_start  = float(close.loc[oos_idx[0]])
        bh_end    = float(close.loc[oos_idx[-1]])
        bh_return = (bh_end - bh_start) / bh_start * 100 if bh_start > 0 else 0

        avg_hold = float(np.mean([t["hold_days"] for t in trades])) if trades else 0

        metrics = {
            "total_trades":   len(trades),
            "winning_trades": len(wins),
            "losing_trades":  len(loses),
            "win_rate":       round(len(wins) / len(trades) * 100, 1) if trades else 0,
            "total_return":   round(total_return, 2),
            "avg_win_pct":    round(float(np.mean([t["ret_pct"] for t in wins])),  2) if wins  else 0,
            "avg_loss_pct":   round(float(np.mean([t["ret_pct"] for t in loses])), 2) if loses else 0,
            "avg_hold_days":  round(avg_hold, 1),
            "max_drawdown":   round(_max_drawdown(equity_values), 2),
            "sharpe_ratio":   round(_sharpe(equity_values), 2),
            "profit_factor":  round(
                sum(t["ret_pct"] for t in wins) / abs(sum(t["ret_pct"] for t in loses)), 2
            ) if loses and any(t["ret_pct"] < 0 for t in loses) else float("inf"),
            "bull_filtered":  int(sum(1 for i, d in enumerate(oos_idx)
                                      if float(ret20.iloc[oos_start_idx + i]
                                               if not pd.isna(ret20.iloc[oos_start_idx + i]) else 0) > bull_filter_pct)),
        }

        return {
            "success":         True,
            "trades":          trades,
            "metrics":         metrics,
            "equity_curve":    equity_curve,
            "prob_series":     prob_series,
            "buy_hold_return": round(bh_return, 2),
            "oos_start":       oos_idx[0].strftime("%Y-%m-%d"),
            "oos_end":         oos_idx[-1].strftime("%Y-%m-%d"),
            "entry_threshold": entry_threshold,
            "exit_threshold":  exit_threshold,
            "bull_filter_pct": bull_filter_pct,
        }

    except Exception as e:
        logger.error(f"[{symbol}] 组合策略回测异常: {e}", exc_info=True)
        return {"success": False, "message": str(e)}
