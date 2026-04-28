# -*- coding: utf-8 -*-
"""
Qlib + LLM 融合对冲套利引擎 v2
优化点：
  1. 真实交易成本（佣金+印花税+滑点）
  2. Half-Kelly 动态仓位（滚动胜率）
  3. 自适应 Z-score 窗口（按市场 regime 切换 30/60/90 日）
  4. 模拟投票代理2改用真实成交额代理
  5. 强弱对冲回测（个股 vs 上证50）
"""

import logging
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from modules.qlib_signals  import (SignalGenerator, QlibDataProvider,
                                    ArbitrageSignal, AB_PAIRS, SSE50_ETF,
                                    FactorLibrary)
from modules.llm_agents    import (run_voting, VotingResult, AgentVote,
                                    MIN_YES_VOTES,
                                    PROVIDER_ANTHROPIC, PROVIDER_OPENAI)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 交易成本常量（A 股）
# ══════════════════════════════════════════════════════════════════
_COMMISSION   = 0.0003   # 双边佣金 万3
_STAMP_DUTY   = 0.001    # 印花税 千1（仅卖出）
_SLIPPAGE     = 0.0005   # 单边滑点估算
# 单腿完整往返成本 = 买入(佣金+滑点) + 卖出(佣金+印花+滑点)
_COST_PER_LEG = _COMMISSION + _STAMP_DUTY + _SLIPPAGE * 2   # ≈ 0.0023
# 一对（两腿）完整往返
_COST_RT      = _COST_PER_LEG * 2                           # ≈ 0.0046


# ══════════════════════════════════════════════════════════════════
# 数据结构
# ══════════════════════════════════════════════════════════════════

@dataclass
class OpenPosition:
    pair_name:        str
    signal_type:      str
    direction:        str
    long_sym:         str
    short_sym:        str
    entry_price_long:  float
    entry_price_short: float
    size_long:        float
    size_short:       float
    stop_loss_pct:    float
    take_profit_pct:  float
    entry_date:       str
    entry_zscore:     float
    current_pnl_pct:  float = 0.0
    hold_days:        int   = 0


@dataclass
class TradeRecord:
    pair_name:    str
    signal_type:  str
    direction:    str
    entry_date:   str
    exit_date:    str
    hold_days:    int
    entry_zscore: float
    exit_zscore:  float
    pnl_pct:      float    # 净盈亏%（已扣成本）
    exit_reason:  str
    yes_votes:    int
    size_pct:     float
    position_pct: float    # Kelly 仓位
    cost_pct:     float    # 本次交易成本%


@dataclass
class DailyDecision:
    date:            str
    signal:          ArbitrageSignal
    voting:          VotingResult
    allow_trade:     bool
    long_sym:        str
    short_sym:       str
    direction:       str
    size_long_cny:   float
    size_short_cny:  float
    size_lot_long:   int
    size_lot_short:  int
    stop_loss_pct:   float
    take_profit_pct: float
    max_hold_days:   int
    risk_note:       str


# ══════════════════════════════════════════════════════════════════
# 辅助函数
# ══════════════════════════════════════════════════════════════════

def _adaptive_window(regime: str) -> int:
    """根据市场环境选择 Z-score 计算窗口"""
    return {"high_vol": 30, "trending": 45, "low_vol": 90}.get(regime, 60)


def _adaptive_stop(daily_vol: float, regime: str) -> float:
    """根据波动率和市场环境计算自适应止损比例"""
    mult = {"high_vol": 3.0, "trending": 2.5, "oscillating": 2.0, "low_vol": 1.5}.get(regime, 2.0)
    return float(np.clip(daily_vol * mult, 0.010, 0.040))


def _half_kelly(win_rate: float, rr: float) -> float:
    """Half-Kelly 仓位比例，上限 0.20，下限 0.04"""
    kelly = max(0.0, win_rate - (1.0 - win_rate) / max(rr, 0.1)) * 0.5
    return float(np.clip(kelly, 0.04, 0.20))


def _rolling_win_rate(trades: list, window: int = 20, prior: float = 0.55) -> float:
    """用最近 window 笔交易估算胜率，不足时用 prior 平滑"""
    if not trades:
        return prior
    recent = trades[-window:]
    wins   = sum(1 for t in recent if t.pnl_pct > 0)
    # 贝叶斯平滑：加入10次 prior 样本
    smooth_n = 10
    return (wins + smooth_n * prior) / (len(recent) + smooth_n)


def _precompute_ab_multi_window(a_cl: pd.Series, b_cl: pd.Series,
                                  fx_rate: float) -> pd.DataFrame:
    """
    预计算三种窗口（30/60/90日）的 AB 比价 Z-score，
    以及原始比价和相关性，供自适应选择。
    """
    df = pd.DataFrame({"a": a_cl, "b": b_cl}).dropna()
    df["ratio"]      = df["a"] / (df["b"] * fx_rate)
    df["corr_20d"]   = df["a"].pct_change().rolling(20).corr(df["b"].pct_change())
    # 近5日成交额代理（用a股价 × 相对波动作为proxy，回测无实际成交额）
    df["vol_5d_pct"] = df["a"].pct_change().rolling(5).std()

    for w in (30, 60, 90):
        mn = df["ratio"].rolling(w, min_periods=max(15, w // 2)).mean()
        sd = df["ratio"].rolling(w, min_periods=max(15, w // 2)).std().clip(lower=1e-9)
        df[f"z{w}"] = (df["ratio"] - mn) / sd
        df[f"sp{w}"] = (df["ratio"] / mn.clip(lower=1e-9) - 1) * 100

    return df


def _get_adaptive_z(row: pd.Series, regime: str) -> tuple[float, float]:
    """返回 (zscore, spread_pct)，窗口由 regime 决定"""
    w    = _adaptive_window(regime)
    z    = row.get(f"z{w}", np.nan)
    sp   = row.get(f"sp{w}", np.nan)
    if pd.isna(z):
        # 降级到60日
        z  = row.get("z60", np.nan)
        sp = row.get("sp60", np.nan)
    return float(z) if not pd.isna(z) else np.nan, float(sp) if not pd.isna(sp) else 0.0


# ══════════════════════════════════════════════════════════════════
# 风险控制器
# ══════════════════════════════════════════════════════════════════

class RiskController:
    def __init__(self, max_pairs: int = 2, max_consec_losses: int = 2):
        self.max_pairs         = max_pairs
        self.max_consec_losses = max_consec_losses
        self.active_pairs:     list[OpenPosition] = []
        self.today_losses:     int  = 0
        self.consec_losses:    int  = 0
        self.today_stopped:    bool = False

    def can_open(self, new_signal: ArbitrageSignal) -> tuple[bool, str]:
        if self.today_stopped:
            return False, "当日已触发连续亏损停止交易"
        if len(self.active_pairs) >= self.max_pairs:
            return False, f"持仓已满 {self.max_pairs} 组"
        new_syms = {new_signal.long_sym, new_signal.short_sym}
        for pos in self.active_pairs:
            if new_syms & {pos.long_sym, pos.short_sym}:
                return False, f"标的重复持仓"
        now = datetime.now()
        if now.weekday() == 4 and now.hour >= 15:
            return False, "周五收盘前不开新仓"
        return True, "通过"

    def check_weekend_close(self) -> list[str]:
        now = datetime.now()
        if now.weekday() == 4 and now.hour >= 14:
            return [p.pair_name for p in self.active_pairs]
        return []

    def record_trade_result(self, pnl_pct: float):
        if pnl_pct < 0:
            self.consec_losses += 1
            self.today_losses  += 1
        else:
            self.consec_losses = 0
        if self.consec_losses >= self.max_consec_losses:
            self.today_stopped = True

    def reset_daily(self):
        self.today_losses  = 0
        self.today_stopped = False


# ══════════════════════════════════════════════════════════════════
# 仓位计算器（Half-Kelly 动态）
# ══════════════════════════════════════════════════════════════════

class PositionSizer:
    def __init__(self, capital: float, max_risk_pct: float = 0.03,
                 max_leg_pct: float = 0.15):
        self.capital     = capital
        self.max_risk    = capital * max_risk_pct
        self.max_leg_amt = capital * max_leg_pct

    def calc(self, signal: ArbitrageSignal, voting: VotingResult,
             win_rate_estimate: float = 0.55) -> dict:
        sl = voting.final_stop_pct
        tp = signal.take_profit_pct
        rr = tp / max(sl, 0.001)

        kelly      = _half_kelly(win_rate_estimate, rr)
        risk_based = self.max_risk / max(sl, 0.001)
        raw_size   = min(risk_based, self.max_leg_amt, self.capital * kelly)
        final_size = max(5000, min(raw_size * voting.final_size_mult, self.max_leg_amt))

        price_long  = signal.trigger_price_long
        price_short = signal.trigger_price_short
        lots_long   = max(1, int(final_size / (price_long  * 100))) if price_long  > 0 else 1
        lots_short  = max(1, int(final_size / (price_short * 100))) if price_short > 0 else 1

        size_long_cny  = lots_long  * price_long  * 100
        size_short_cny = lots_short * price_short * 100

        return {
            "size_long_cny":  round(size_long_cny,  0),
            "size_short_cny": round(size_short_cny, 0),
            "size_pct":       round(size_long_cny / self.capital, 4),
            "lots_long":      lots_long,
            "lots_short":     lots_short,
            "kelly_frac":     round(kelly, 4),
            "rr":             round(rr, 2),
            "position_pct":   round(kelly, 4),
        }


# ══════════════════════════════════════════════════════════════════
# 主引擎
# ══════════════════════════════════════════════════════════════════

class QlibHedgeEngine:

    def __init__(self, capital: float, api_key: str = "",
                 entry_z: float = 1.2, period: str = "1y",
                 llm_provider: str = PROVIDER_ANTHROPIC):
        self.capital        = capital
        self.api_key        = api_key
        self.llm_provider   = llm_provider
        self.entry_z        = entry_z
        self.period         = period
        self._data_provider = QlibDataProvider()
        self.gen            = SignalGenerator(self._data_provider)
        self.risk           = RiskController()
        self.sizer          = PositionSizer(capital)
        self.trade_history: list[TradeRecord] = []

    # ── 每日扫描 ──────────────────────────────────────────────────

    def run_daily_scan(self, symbols: list[str], name_map: dict) -> list[DailyDecision]:
        self.risk.reset_daily()
        decisions: list[DailyDecision] = []
        today = datetime.now().strftime("%Y-%m-%d")

        ab_signals  = self.gen.scan_ab_signals(period=self.period, entry_z=self.entry_z)
        str_signals = self.gen.scan_strength_signals(symbols, name_map,
                                                     period=self.period, entry_z=1.5)
        all_signals = ab_signals + str_signals

        for sig in all_signals[:6]:
            ok, reason = self.risk.can_open(sig)
            if not ok:
                continue

            win_rate = _rolling_win_rate(self.trade_history)
            voting   = run_voting(sig, self.api_key, provider=self.llm_provider)

            if not voting.allow_trade:
                decisions.append(self._build_decision(
                    today, sig, voting, allow=False,
                    note=f"LLM拒绝（{voting.yes_votes}/5票）"))
                continue

            sz       = self.sizer.calc(sig, voting, win_rate)
            decision = self._build_decision(today, sig, voting, allow=True, size=sz)
            decisions.append(decision)

        return decisions

    def _build_decision(self, date: str, sig: ArbitrageSignal,
                         voting: VotingResult, allow: bool,
                         size: dict = None, note: str = "") -> DailyDecision:
        sz = size or {"size_long_cny": 0, "size_short_cny": 0,
                      "size_pct": 0, "lots_long": 0, "lots_short": 0}
        concerns = []
        for v in voting.agent_votes:
            concerns.extend(v.concerns)
        return DailyDecision(
            date=date, signal=sig, voting=voting, allow_trade=allow,
            long_sym=sig.long_sym, short_sym=sig.short_sym, direction=sig.direction,
            size_long_cny=sz["size_long_cny"], size_short_cny=sz["size_short_cny"],
            size_lot_long=sz["lots_long"], size_lot_short=sz["lots_short"],
            stop_loss_pct=voting.final_stop_pct, take_profit_pct=sig.take_profit_pct,
            max_hold_days=3,
            risk_note=(note or "; ".join(set(concerns[:3]))),
        )

    # ── AB 股套利回测（全优化版）─────────────────────────────────

    def backtest(self,
                  ab_pair_name: str,
                  extra_symbols: list = None,
                  name_map: dict = None,
                  period: str = "2y",
                  entry_z: float = 1.2,
                  stop_pct: float = None,   # None = 自适应
                  tp_pct:   float = None,   # None = 自适应
                  use_llm_simulation: bool = True) -> dict:
        name_map = name_map or {}
        if ab_pair_name not in AB_PAIRS:
            return {"success": False, "message": f"未知 AB 对：{ab_pair_name}"}

        a_sym, b_sym, ccy = AB_PAIRS[ab_pair_name]
        fx      = self._data_provider.get_fx(ccy)
        a_cl    = self._data_provider.get_close(a_sym, period)
        b_cl    = self._data_provider.get_close(b_sym, period)
        idx_cl  = self._data_provider.get_close(SSE50_ETF, period)

        # 获取 A 股成交量（用于改进的资金面代理）
        a_tv_df = self._data_provider.get_volume_turnover(a_sym, period)

        if len(a_cl) < 100 or len(b_cl) < 100:
            return {"success": False, "message": "历史数据不足（需要 ≥ 100 交易日）"}

        # ── 预计算多窗口因子 ──────────────────────────────────────
        ab_df  = _precompute_ab_multi_window(a_cl, b_cl, fx)
        reg_df = FactorLibrary.market_regime(idx_cl) if not idx_cl.empty else pd.DataFrame()

        # 把成交额对齐到 ab_df
        if not a_tv_df.empty:
            tv_aligned = a_tv_df["turnover_cny"].reindex(ab_df.index, method="ffill")
            tv_5d = tv_aligned.rolling(5, min_periods=1).mean()
            ab_df["turnover_5d"] = tv_5d
        else:
            ab_df["turnover_5d"] = np.nan

        # ── 回测状态 ─────────────────────────────────────────────
        trades:      list[TradeRecord] = []
        nav          = [1.0]
        dates        = []
        in_pos       = False
        entry_date   = ""
        entry_idx    = 0
        entry_z_val  = 0.0
        entry_pnl    = 0.0
        direction    = ""
        position_pct = 0.10      # 初始仓位（Kelly 还没数据时的 prior）
        consec_losses = 0
        today_stop   = False
        last_pair_exit = -999    # 防止连续翻转（冷却3日）

        for i in range(90, len(ab_df)):
            row    = ab_df.iloc[i]
            date_i = ab_df.index[i]

            # ── 市场环境 ──────────────────────────────────────────
            regime = "unknown"
            if not reg_df.empty:
                loc = reg_df.index.get_indexer([date_i], method="nearest")[0]
                if loc >= 0:
                    regime = reg_df.iloc[loc]["regime"]

            # ── 自适应 Z-score ────────────────────────────────────
            z, sp = _get_adaptive_z(row, regime)
            if pd.isna(z):
                nav.append(nav[-1])
                dates.append(date_i)
                continue

            # ── 自适应止损止盈 ────────────────────────────────────
            daily_vol_a = ab_df["a"].pct_change().iloc[max(0, i-20):i].std()
            _stop = stop_pct if stop_pct is not None else _adaptive_stop(daily_vol_a, regime)
            _tp   = tp_pct   if tp_pct   is not None else _stop * 2.5

            # ── 模拟 LLM 投票 ─────────────────────────────────────
            tv_val = float(row.get("turnover_5d", np.nan))
            if use_llm_simulation:
                win_r = _rolling_win_rate(trades)
                yes   = _simulate_llm_votes_v2(z, sp, regime, _stop, _tp, tv_val, win_r)
            else:
                yes = MIN_YES_VOTES

            # ── 今日停止检查 ──────────────────────────────────────
            day_pnl = 0.0
            if today_stop:
                nav.append(nav[-1])
                dates.append(date_i)
                continue

            # ── 开仓条件 ──────────────────────────────────────────
            if not in_pos and yes >= MIN_YES_VOTES and abs(z) >= entry_z:
                # 冷却期：上次平仓后至少等3日
                if (i - last_pair_exit) >= 3:
                    # 高波动市场不开新仓
                    if regime != "high_vol":
                        in_pos      = True
                        entry_date  = str(date_i)[:10]
                        entry_idx   = i
                        entry_z_val = z
                        direction   = "空A多B" if z > 0 else "多A空B"
                        entry_pnl   = -_COST_RT  # 开仓即扣成本
                        # 动态仓位
                        win_r       = _rolling_win_rate(trades)
                        position_pct = _half_kelly(win_r, _tp / max(_stop, 0.001))

            elif in_pos:
                # ── 按日计算对冲收益 ──────────────────────────────
                if i > entry_idx:
                    a_ret = np.log(row["a"] / ab_df["a"].iloc[i - 1] + 1e-10)
                    b_ret = np.log(row["b"] / ab_df["b"].iloc[i - 1] + 1e-10)
                    hedge_sign = -1 if direction == "空A多B" else 1
                    day_pnl    = hedge_sign * (a_ret - b_ret)
                    entry_pnl += day_pnl

                hold_d = i - entry_idx

                # ── 平仓条件 ──────────────────────────────────────
                exit_reason = None
                if entry_pnl >= _tp:
                    exit_reason = "take_profit"
                elif entry_pnl <= -_stop:
                    exit_reason = "stop_loss"
                elif abs(z) <= 0.3:
                    exit_reason = "signal_close"
                elif hold_d >= 5:
                    exit_reason = "max_hold"
                elif date_i.weekday() == 4:
                    exit_reason = "forced_weekend"

                if exit_reason:
                    gross_pnl = entry_pnl        # 已含开仓成本
                    net_pnl   = gross_pnl        # 关仓成本已在开仓时一并扣除

                    trades.append(TradeRecord(
                        pair_name    = ab_pair_name,
                        signal_type  = "ab_spread",
                        direction    = direction,
                        entry_date   = entry_date,
                        exit_date    = str(date_i)[:10],
                        hold_days    = hold_d,
                        entry_zscore = round(entry_z_val, 3),
                        exit_zscore  = round(z, 3),
                        pnl_pct      = round(net_pnl * 100, 3),
                        exit_reason  = exit_reason,
                        yes_votes    = yes,
                        size_pct     = round(position_pct, 4),
                        position_pct = round(position_pct, 4),
                        cost_pct     = round(_COST_RT * 100, 4),
                    ))
                    if net_pnl < 0:
                        consec_losses += 1
                        if consec_losses >= 2:
                            today_stop = True
                    else:
                        consec_losses = 0

                    last_pair_exit = i
                    in_pos    = False
                    entry_pnl = 0.0

            nav.append(nav[-1] * (1 + day_pnl * position_pct))
            dates.append(date_i)

        nav_s = pd.Series(nav[1:], index=dates)
        dd_s  = nav_s / nav_s.cummax() - 1

        label = f"{ab_pair_name} AB套利（AI增强·含成本）"
        return _compile_backtest_result(nav_s, dd_s, trades, label)

    # ── 强弱对冲回测（新增）──────────────────────────────────────

    def backtest_strength(self,
                           symbol: str,
                           name: str = "",
                           period: str = "2y",
                           entry_z: float = 1.5,
                           stop_pct: float = None,
                           tp_pct:   float = None,
                           use_llm_simulation: bool = True) -> dict:
        """
        个股 vs 上证50 ETF 强弱对冲回测。
        做强弱分离：个股明显强/弱于大盘时开对冲仓。
        """
        stock_cl = self._data_provider.get_close(symbol, period)
        idx_cl   = self._data_provider.get_close(SSE50_ETF, period)
        tv_df    = self._data_provider.get_volume_turnover(symbol, period)

        if len(stock_cl) < 100 or len(idx_cl) < 100:
            return {"success": False, "message": "数据不足（需要 ≥ 100 交易日）"}

        rs_df  = FactorLibrary.relative_momentum_factor(stock_cl, idx_cl,
                                                         ret_window=20,
                                                         signal_window=60)
        reg_df = FactorLibrary.market_regime(idx_cl)

        # 对齐成交额
        if not tv_df.empty:
            tv_aligned  = tv_df["turnover_cny"].reindex(rs_df.index, method="ffill")
            tv_5d       = tv_aligned.rolling(5, min_periods=1).mean()
            rs_df["turnover_5d"] = tv_5d
        else:
            rs_df["turnover_5d"] = np.nan

        trades:       list[TradeRecord] = []
        nav           = [1.0]
        dates         = []
        in_pos        = False
        entry_date    = ""
        entry_idx     = 0
        entry_z_val   = 0.0
        entry_pnl     = 0.0
        direction     = ""
        position_pct  = 0.10
        consec_losses = 0
        today_stop    = False
        last_exit     = -999
        label_name    = name or symbol

        for i in range(60, len(rs_df)):
            row    = rs_df.iloc[i]
            date_i = rs_df.index[i]

            z = float(row["rel_zscore"])
            if pd.isna(z):
                nav.append(nav[-1])
                dates.append(date_i)
                continue

            regime = "unknown"
            if not reg_df.empty:
                loc = reg_df.index.get_indexer([date_i], method="nearest")[0]
                if loc >= 0:
                    regime = reg_df.iloc[loc]["regime"]

            stock_vol = float(row.get("stock_vol_20d", 0.20))
            _stop = stop_pct if stop_pct is not None else _adaptive_stop(
                stock_vol / np.sqrt(252), regime)
            _tp   = tp_pct if tp_pct is not None else _stop * 2.5

            tv_val = float(row.get("turnover_5d", np.nan))
            if use_llm_simulation:
                win_r = _rolling_win_rate(trades)
                sp = float(row.get("rel_spread", 0)) * 100
                yes = _simulate_llm_votes_v2(z, sp, regime, _stop, _tp, tv_val, win_r)
            else:
                yes = MIN_YES_VOTES

            day_pnl = 0.0
            if today_stop:
                nav.append(nav[-1])
                dates.append(date_i)
                continue

            if not in_pos and yes >= MIN_YES_VOTES and abs(z) >= entry_z:
                if (i - last_exit) >= 3 and regime != "high_vol":
                    in_pos       = True
                    entry_date   = str(date_i)[:10]
                    entry_idx    = i
                    entry_z_val  = z
                    direction    = "多股空指" if z > 0 else "空股多指"
                    entry_pnl    = -_COST_RT
                    win_r        = _rolling_win_rate(trades)
                    position_pct = _half_kelly(win_r, _tp / max(_stop, 0.001))

            elif in_pos:
                if i > entry_idx:
                    st_ret = float(row["stock"].pct_change().iloc[0] if hasattr(row["stock"], "pct_change")
                                   else (stock_cl.iloc[i] / stock_cl.iloc[i-1] - 1))
                    ix_ret = float(idx_cl.iloc[i] / idx_cl.iloc[i-1] - 1)
                    hedge_sign = 1 if direction == "多股空指" else -1
                    day_pnl    = hedge_sign * (st_ret - ix_ret)
                    entry_pnl += day_pnl

                hold_d = i - entry_idx
                exit_reason = None
                if entry_pnl >= _tp:
                    exit_reason = "take_profit"
                elif entry_pnl <= -_stop:
                    exit_reason = "stop_loss"
                elif abs(z) <= 0.3:
                    exit_reason = "signal_close"
                elif hold_d >= 5:
                    exit_reason = "max_hold"
                elif date_i.weekday() == 4:
                    exit_reason = "forced_weekend"

                if exit_reason:
                    trades.append(TradeRecord(
                        pair_name    = f"{label_name} vs 上证50",
                        signal_type  = "strength_hedge",
                        direction    = direction,
                        entry_date   = entry_date,
                        exit_date    = str(date_i)[:10],
                        hold_days    = hold_d,
                        entry_zscore = round(entry_z_val, 3),
                        exit_zscore  = round(z, 3),
                        pnl_pct      = round(entry_pnl * 100, 3),
                        exit_reason  = exit_reason,
                        yes_votes    = yes,
                        size_pct     = round(position_pct, 4),
                        position_pct = round(position_pct, 4),
                        cost_pct     = round(_COST_RT * 100, 4),
                    ))
                    if entry_pnl < 0:
                        consec_losses += 1
                        if consec_losses >= 2:
                            today_stop = True
                    else:
                        consec_losses = 0
                    last_exit  = i
                    in_pos     = False
                    entry_pnl  = 0.0

            nav.append(nav[-1] * (1 + day_pnl * position_pct))
            dates.append(date_i)

        nav_s = pd.Series(nav[1:], index=dates)
        dd_s  = nav_s / nav_s.cummax() - 1
        return _compile_backtest_result(nav_s, dd_s, trades,
                                        f"{label_name} 强弱对冲（AI增强·含成本）")


# ══════════════════════════════════════════════════════════════════
# 改进版模拟投票（v2）
# ══════════════════════════════════════════════════════════════════

def _simulate_llm_votes_v2(z: float, spread_pct: float, regime: str,
                             stop_pct: float, tp_pct: float,
                             turnover_5d: float,
                             win_rate: float) -> int:
    """
    改进版5代理模拟投票，对应真实 LLM 代理的核心判断逻辑：
    1. 技术面：自适应Z区间 + 相关性
    2. 资金面：用真实成交额代理（非 Z 强度）
    3. 市场环境：regime + high_vol 一票否决
    4. 策略逻辑：盈亏比 + 价差合理性
    5. 风控：滚动胜率 + 极端Z
    """
    yes = 0
    az  = abs(z)
    rr  = tp_pct / max(stop_pct, 0.001)

    # 代理1（技术面）：Z在合理区间且不在高波动期
    z_lo = 1.0 if regime == "high_vol" else 1.2
    z_hi = 2.5 if regime == "high_vol" else 2.8
    if z_lo <= az <= z_hi:
        yes += 1

    # 代理2（资金面）：用真实成交额代理（5日均额 vs 500万阈值）
    if not np.isnan(turnover_5d):
        if turnover_5d >= 5_000_0000:   # ≥5000万
            yes += 1
        # 不足则不加票（真实代理会反对）
    else:
        # 无数据时用保守代理：价差越大资金关注度越高
        if az > 1.8:
            yes += 1

    # 代理3（市场环境）：high_vol 直接否决，其余按regime打分
    if regime == "high_vol":
        pass  # 不加票
    elif regime in ("low_vol", "oscillating"):
        yes += 1
    elif regime == "trending":
        if az < 2.0:    # 趋势市只接受中等偏离
            yes += 1

    # 代理4（策略逻辑）：盈亏比+价差合理性
    spread_abs = abs(spread_pct)
    if rr >= 2.0 and 1.5 <= spread_abs <= 8.0:
        yes += 1
    elif rr >= 1.8 and spread_abs < 10.0:
        yes += 1

    # 代理5（风控）：综合滚动胜率 + Z上限 + regime
    if az <= 2.5 and regime != "high_vol" and win_rate >= 0.45:
        yes += 1

    return yes


# ══════════════════════════════════════════════════════════════════
# 强弱回测日收益计算辅助
# ══════════════════════════════════════════════════════════════════

def _strength_day_pnl(stock_cl: pd.Series, idx_cl: pd.Series,
                       i: int, direction: str) -> float:
    if i <= 0 or i >= len(stock_cl) or i >= len(idx_cl):
        return 0.0
    st_ret = float(stock_cl.iloc[i] / stock_cl.iloc[i-1] - 1)
    ix_ret = float(idx_cl.iloc[i] / idx_cl.iloc[i-1] - 1)
    return (st_ret - ix_ret) if direction == "多股空指" else (ix_ret - st_ret)


# ══════════════════════════════════════════════════════════════════
# 回测结果汇编
# ══════════════════════════════════════════════════════════════════

def _compile_backtest_result(nav_s: pd.Series, dd_s: pd.Series,
                              trades: list[TradeRecord], label: str) -> dict:
    if len(nav_s) < 10:
        return {"success": False, "message": "数据不足"}

    daily_ret = nav_s.pct_change().dropna()
    total_ret = (nav_s.iloc[-1] - 1) * 100
    ann_ret   = ((nav_s.iloc[-1]) ** (252 / max(len(nav_s), 1)) - 1) * 100
    ann_vol   = daily_ret.std() * np.sqrt(252) * 100
    sharpe    = ann_ret / max(ann_vol, 0.001)
    max_dd    = dd_s.min() * 100

    wins   = [t for t in trades if t.pnl_pct > 0]
    loses  = [t for t in trades if t.pnl_pct <= 0]
    win_rt = len(wins) / max(len(trades), 1) * 100
    avg_w  = float(np.mean([t.pnl_pct for t in wins]))  if wins  else 0.0
    avg_l  = float(np.mean([t.pnl_pct for t in loses])) if loses else 0.0
    pf     = abs(avg_w * len(wins)) / max(abs(avg_l * len(loses)), 1e-9)
    avg_cost = float(np.mean([t.cost_pct for t in trades])) if trades else _COST_RT * 100

    exit_counts = {}
    for t in trades:
        exit_counts[t.exit_reason] = exit_counts.get(t.exit_reason, 0) + 1

    # 动态仓位统计
    avg_pos = float(np.mean([t.position_pct for t in trades])) if trades else 0.10
    max_pos = float(max([t.position_pct for t in trades])) if trades else 0.10

    return {
        "success":     True,
        "label":       label,
        "nav":         nav_s,
        "drawdown":    dd_s,
        "trades":      trades,
        "exit_counts": exit_counts,
        "metrics": {
            "total_return":    round(total_ret, 2),
            "ann_return":      round(ann_ret,   2),
            "ann_vol":         round(ann_vol,   2),
            "sharpe":          round(sharpe,    3),
            "max_drawdown":    round(max_dd,    2),
            "total_trades":    len(trades),
            "win_rate":        round(win_rt,    1),
            "avg_win_pct":     round(avg_w,     3),
            "avg_loss_pct":    round(avg_l,     3),
            "profit_factor":   round(pf,        3),
            "avg_hold_days":   round(float(np.mean([t.hold_days for t in trades])) if trades else 0, 1),
            "avg_cost_pct":    round(avg_cost,  4),
            "avg_position_pct": round(avg_pos,  4),
            "max_position_pct": round(max_pos,  4),
        },
    }


# ══════════════════════════════════════════════════════════════════
# 日报生成
# ══════════════════════════════════════════════════════════════════

def generate_daily_report(decisions: list[DailyDecision],
                           capital: float,
                           backtest_result: dict = None) -> str:
    today = datetime.now().strftime("%Y年%m月%d日 %H:%M")
    lines = [
        f"# ⚖️ AI增强对冲套利日报  {today}",
        "",
        f"> 资金规模：**¥{capital:,.0f}**  "
        f"单组最大风险：**3%（¥{capital*0.03:,.0f}）**  "
        f"最多同时持仓：**2组**",
        "",
        "> 本日报由 Qlib+LLM 多智能体系统自动生成，已含交易成本估算，仅供学习参考，不构成投资建议。",
        "",
    ]

    allowed  = [d for d in decisions if d.allow_trade]
    rejected = [d for d in decisions if not d.allow_trade]

    lines += ["## 一、今日开仓决策", ""]
    if allowed:
        for d in allowed:
            v = d.voting
            lines += [
                f"### ✅ {d.signal.pair_name} —— {d.direction}",
                "",
                f"| 项目 | 数值 |",
                f"|------|------|",
                f"| 做多标的 | `{d.long_sym}` @ ¥{d.signal.trigger_price_long:.3f} |",
                f"| 做空标的 | `{d.short_sym}` @ ¥{d.signal.trigger_price_short:.3f} |",
                f"| 做多金额 | ¥{d.size_long_cny:,.0f}（{d.size_lot_long} 手）|",
                f"| 做空金额 | ¥{d.size_short_cny:,.0f}（{d.size_lot_short} 手）|",
                f"| Z-score | {d.signal.zscore:.3f}（偏离 {d.signal.spread_pct:+.2f}%）|",
                f"| 止损 | {d.stop_loss_pct*100:.2f}%  止盈 {d.take_profit_pct*100:.2f}%  最大持仓 {d.max_hold_days}日 |",
                f"| 预估成本 | {_COST_RT*100:.2f}%（佣金+印花+滑点）|",
                f"| LLM投票 | **{v.yes_votes}/5票通过** |",
                f"| 市场环境 | {d.signal.market_regime} |",
                "",
                f"**智能体摘要：**",
            ]
            for av in v.agent_votes:
                emoji = "✅" if av.vote else "❌"
                lines.append(f"- {emoji} **{av.agent}**（{av.confidence:.0%}）：{av.reason}")
            if d.risk_note:
                lines.append(f"\n⚠️ 风控提示：{d.risk_note}")
            lines.append("")
    else:
        lines += ["*今日无满足4票通过的开仓机会*", ""]

    if rejected:
        lines += ["## 二、被拒信号", ""]
        for d in rejected:
            v = d.voting
            lines.append(
                f"- ❌ **{d.signal.pair_name}** {d.direction}  "
                f"Z={d.signal.zscore:.2f}  投票 {v.yes_votes}/5票  "
                f"原因：{d.risk_note or v.summary.split(chr(10))[0]}"
            )
        lines.append("")

    if backtest_result and backtest_result.get("success"):
        m  = backtest_result["metrics"]
        ec = backtest_result.get("exit_counts", {})
        lines += [
            "## 三、策略历史回测摘要",
            "",
            f"| 指标 | 数值 |",
            f"|------|------|",
            f"| 年化收益 | {m['ann_return']:+.2f}% |",
            f"| 夏普比率 | {m['sharpe']:.3f} |",
            f"| 最大回撤 | {m['max_drawdown']:.2f}% |",
            f"| 胜率 | {m['win_rate']:.1f}% |",
            f"| 总交易次数 | {m['total_trades']} |",
            f"| 平均盈利 | {m['avg_win_pct']:+.3f}% |",
            f"| 平均亏损 | {m['avg_loss_pct']:+.3f}% |",
            f"| 盈利因子 | {m['profit_factor']:.3f} |",
            f"| 平均持仓 | {m['avg_hold_days']:.1f}日 |",
            f"| 平均成本 | {m['avg_cost_pct']:.3f}% / 笔 |",
            f"| 平均仓位 | {m['avg_position_pct']*100:.1f}% |",
            "",
        ]
        if ec:
            ec_cn = {"take_profit": "止盈", "stop_loss": "止损",
                     "signal_close": "信号回归", "max_hold": "超期",
                     "forced_weekend": "周末强平"}
            lines.append("**平仓原因：** " +
                         "  ".join(f"{ec_cn.get(k,k)}×{v}" for k, v in ec.items()))
            lines.append("")

    lines += [
        "## 四、风控规则（自动执行）",
        "",
        "| 规则 | 参数 |",
        "|------|------|",
        f"| 最多同时持仓 | **2组** |",
        f"| 单组最大风险 | **总资金3%** |",
        f"| 连续亏损止停 | **连续2笔停止当日** |",
        f"| 最长持仓 | **5个交易日** |",
        f"| 平仓冷却 | **平仓后3日内不重开** |",
        f"| 高波动拦截 | **regime=high_vol 不开仓** |",
        f"| 周末平仓 | **周五强制平仓** |",
        f"| 交易成本 | **{_COST_RT*100:.2f}% / 对（佣金+印花+滑点）** |",
        f"| 开仓条件 | **5智能体 ≥ 4票** |",
        "",
        f"*生成时间：{today}*",
    ]

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# 全局策略扫描优化器
# ══════════════════════════════════════════════════════════════════

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass as _dc
from typing import Callable

# 默认参数网格
DEFAULT_PARAM_GRID = {
    "entry_z":  [1.0, 1.2, 1.5, 1.8],
    "stop_pct": [None, 0.015, 0.020, 0.025],   # None = 自适应
    "tp_pct":   [None],                          # 始终用止损×2.5
}

# 综合评分权重（可调）
SCORE_WEIGHTS = {
    "sharpe":         0.30,
    "win_rate":       0.20,
    "profit_factor":  0.20,
    "max_drawdown":   0.15,   # 负向，越小越好
    "total_trades":   0.15,   # 交易次数充分性
}


@_dc
class SweepResult:
    """单次扫描结果"""
    strategy_type: str      # "ab_spread" | "strength_hedge"
    name:          str      # 标的名称
    symbol_a:      str
    symbol_b:      str
    entry_z:       float
    stop_pct:      str      # "adaptive" or "x.xx%"
    tp_pct:        str
    period:        str
    # 回测指标
    total_return:  float
    ann_return:    float
    sharpe:        float
    max_drawdown:  float
    win_rate:      float
    total_trades:  int
    profit_factor: float
    avg_hold_days: float
    avg_cost_pct:  float
    avg_position_pct: float
    # 综合评分
    score:         float


def _composite_score(m: dict, min_trades: int = 3) -> float:
    """
    综合评分 [0, 1]。
    交易次数不足时大幅惩罚（回测结果不可信）。
    """
    if m["total_trades"] < min_trades:
        return -1.0

    # Sharpe 归一化到 [0,1]（假设合理范围 -2 ~ 3）
    sharpe_n = (m["sharpe"] + 2) / 5
    sharpe_n = max(0.0, min(1.0, sharpe_n))

    # 胜率归一化
    wr_n = m["win_rate"] / 100

    # 盈利因子归一化（合理范围 0 ~ 4）
    pf_n = min(m["profit_factor"] / 4.0, 1.0)

    # 最大回撤：越小越好，归一化
    dd_n = max(0.0, 1.0 + m["max_drawdown"] / 30)  # -30% → 0, 0% → 1

    # 交易次数充分性：≥10笔满分
    trade_n = min(m["total_trades"] / 10.0, 1.0)

    w = SCORE_WEIGHTS
    score = (
        w["sharpe"]        * sharpe_n +
        w["win_rate"]      * wr_n     +
        w["profit_factor"] * pf_n     +
        w["max_drawdown"]  * dd_n     +
        w["total_trades"]  * trade_n
    )
    return round(score, 4)


# ── 数据预取（只拉一次）──────────────────────────────────────────

def _fetch_ab_data(pair_name: str, period: str,
                    provider: QlibDataProvider) -> dict | None:
    """拉取单个 AB 对的全部数据，返回 None 表示数据不足"""
    try:
        a_sym, b_sym, ccy = AB_PAIRS[pair_name]
        fx     = provider.get_fx(ccy)
        a_cl   = provider.get_close(a_sym, period)
        b_cl   = provider.get_close(b_sym, period)
        idx_cl = provider.get_close(SSE50_ETF, period)
        a_tv   = provider.get_volume_turnover(a_sym, period)
        if len(a_cl) < 100 or len(b_cl) < 100:
            return None
        ab_df  = _precompute_ab_multi_window(a_cl, b_cl, fx)
        reg_df = FactorLibrary.market_regime(idx_cl) if not idx_cl.empty else pd.DataFrame()
        if not a_tv.empty:
            tv_aligned = a_tv["turnover_cny"].reindex(ab_df.index, method="ffill")
            ab_df["turnover_5d"] = tv_aligned.rolling(5, min_periods=1).mean()
        else:
            ab_df["turnover_5d"] = float("nan")
        return {"ab_df": ab_df, "reg_df": reg_df,
                "a_sym": a_sym, "b_sym": b_sym}
    except Exception as e:
        logger.warning(f"_fetch_ab_data({pair_name}): {e}")
        return None


def _fetch_strength_data(symbol: str, period: str,
                          provider: QlibDataProvider) -> dict | None:
    try:
        stock_cl = provider.get_close(symbol, period)
        idx_cl   = provider.get_close(SSE50_ETF, period)
        tv_df    = provider.get_volume_turnover(symbol, period)
        if len(stock_cl) < 100 or len(idx_cl) < 100:
            return None
        rs_df  = FactorLibrary.relative_momentum_factor(stock_cl, idx_cl)
        reg_df = FactorLibrary.market_regime(idx_cl)
        if not tv_df.empty:
            tv_a = tv_df["turnover_cny"].reindex(rs_df.index, method="ffill")
            rs_df["turnover_5d"] = tv_a.rolling(5, min_periods=1).mean()
        else:
            rs_df["turnover_5d"] = float("nan")
        return {"rs_df": rs_df, "reg_df": reg_df,
                "stock_cl": stock_cl, "idx_cl": idx_cl}
    except Exception as e:
        logger.warning(f"_fetch_strength_data({symbol}): {e}")
        return None


# ── 纯计算回测（接受预取数据）────────────────────────────────────

def _run_ab_backtest_pure(data: dict, pair_name: str,
                           entry_z: float, stop_pct, tp_pct,
                           period: str) -> SweepResult | None:
    """在预取数据上运行 AB 回测（不拉网络）"""
    try:
        ab_df  = data["ab_df"]
        reg_df = data["reg_df"]

        trades = []
        nav    = [1.0]
        dates  = []
        in_pos = False
        entry_date = ""
        entry_idx  = 0
        entry_z_val = 0.0
        entry_pnl  = 0.0
        direction  = ""
        position_pct = 0.10
        consec_losses = 0
        today_stop = False
        last_exit  = -999

        for i in range(90, len(ab_df)):
            row    = ab_df.iloc[i]
            date_i = ab_df.index[i]

            regime = "unknown"
            if not reg_df.empty:
                loc = reg_df.index.get_indexer([date_i], method="nearest")[0]
                if loc >= 0:
                    regime = reg_df.iloc[loc]["regime"]

            z, sp = _get_adaptive_z(row, regime)
            if pd.isna(z):
                nav.append(nav[-1]); dates.append(date_i); continue

            daily_vol = ab_df["a"].pct_change().iloc[max(0, i-20):i].std()
            _stop = stop_pct if stop_pct is not None else _adaptive_stop(daily_vol, regime)
            _tp   = tp_pct   if tp_pct   is not None else _stop * 2.5

            tv_val = float(row.get("turnover_5d", float("nan")))
            win_r  = _rolling_win_rate(trades)
            yes    = _simulate_llm_votes_v2(z, sp, regime, _stop, _tp, tv_val, win_r)

            day_pnl = 0.0
            if today_stop:
                nav.append(nav[-1]); dates.append(date_i); continue

            if not in_pos and yes >= MIN_YES_VOTES and abs(z) >= entry_z:
                if (i - last_exit) >= 3 and regime != "high_vol":
                    in_pos = True
                    entry_date  = str(date_i)[:10]
                    entry_idx   = i
                    entry_z_val = z
                    direction   = "空A多B" if z > 0 else "多A空B"
                    entry_pnl   = -_COST_RT
                    position_pct = _half_kelly(win_r, _tp / max(_stop, 0.001))

            elif in_pos:
                if i > entry_idx:
                    a_ret = float(np.log(row["a"] / ab_df["a"].iloc[i-1] + 1e-10))
                    b_ret = float(np.log(row["b"] / ab_df["b"].iloc[i-1] + 1e-10))
                    hedge_sign = -1 if direction == "空A多B" else 1
                    day_pnl    = hedge_sign * (a_ret - b_ret)
                    entry_pnl += day_pnl

                hold_d = i - entry_idx
                exit_reason = None
                if   entry_pnl >= _tp:          exit_reason = "take_profit"
                elif entry_pnl <= -_stop:        exit_reason = "stop_loss"
                elif abs(z) <= 0.3:              exit_reason = "signal_close"
                elif hold_d >= 5:                exit_reason = "max_hold"
                elif date_i.weekday() == 4:      exit_reason = "forced_weekend"

                if exit_reason:
                    trades.append(TradeRecord(
                        pair_name=pair_name, signal_type="ab_spread",
                        direction=direction, entry_date=entry_date,
                        exit_date=str(date_i)[:10], hold_days=hold_d,
                        entry_zscore=round(entry_z_val, 3), exit_zscore=round(z, 3),
                        pnl_pct=round(entry_pnl * 100, 3), exit_reason=exit_reason,
                        yes_votes=yes, size_pct=round(position_pct, 4),
                        position_pct=round(position_pct, 4),
                        cost_pct=round(_COST_RT * 100, 4),
                    ))
                    consec_losses = consec_losses + 1 if entry_pnl < 0 else 0
                    if consec_losses >= 2:
                        today_stop = True
                    last_exit = i; in_pos = False; entry_pnl = 0.0

            nav.append(nav[-1] * (1 + day_pnl * position_pct))
            dates.append(date_i)

        if len(nav) < 10 or not trades:
            return None

        nav_s = pd.Series(nav[1:], index=dates)
        r = _compile_backtest_result(nav_s, nav_s / nav_s.cummax() - 1, trades, "")
        if not r["success"]:
            return None
        m = r["metrics"]
        sc = _composite_score(m)
        return SweepResult(
            strategy_type="ab_spread", name=pair_name,
            symbol_a=data["a_sym"], symbol_b=data["b_sym"],
            entry_z=entry_z,
            stop_pct="adaptive" if stop_pct is None else f"{stop_pct*100:.1f}%",
            tp_pct="adaptive" if tp_pct is None else f"{tp_pct*100:.1f}%",
            period=period,
            total_return=m["total_return"], ann_return=m["ann_return"],
            sharpe=m["sharpe"], max_drawdown=m["max_drawdown"],
            win_rate=m["win_rate"], total_trades=m["total_trades"],
            profit_factor=m["profit_factor"], avg_hold_days=m["avg_hold_days"],
            avg_cost_pct=m["avg_cost_pct"], avg_position_pct=m["avg_position_pct"],
            score=sc,
        )
    except Exception as e:
        logger.debug(f"_run_ab_backtest_pure({pair_name}): {e}")
        return None


def _run_strength_backtest_pure(data: dict, symbol: str, name: str,
                                  entry_z: float, stop_pct, tp_pct,
                                  period: str) -> SweepResult | None:
    try:
        rs_df   = data["rs_df"]
        reg_df  = data["reg_df"]
        stock_cl = data["stock_cl"]
        idx_cl  = data["idx_cl"]

        trades = []
        nav    = [1.0]
        dates  = []
        in_pos = False
        entry_date = ""
        entry_idx  = 0
        entry_z_val = 0.0
        entry_pnl  = 0.0
        direction  = ""
        position_pct = 0.10
        consec_losses = 0
        today_stop = False
        last_exit  = -999

        for i in range(60, len(rs_df)):
            row    = rs_df.iloc[i]
            date_i = rs_df.index[i]

            z = float(row["rel_zscore"])
            if pd.isna(z):
                nav.append(nav[-1]); dates.append(date_i); continue

            regime = "unknown"
            if not reg_df.empty:
                loc = reg_df.index.get_indexer([date_i], method="nearest")[0]
                if loc >= 0:
                    regime = reg_df.iloc[loc]["regime"]

            stock_vol = float(row.get("stock_vol_20d", 0.20))
            _stop = stop_pct if stop_pct is not None else _adaptive_stop(
                stock_vol / np.sqrt(252), regime)
            _tp = tp_pct if tp_pct is not None else _stop * 2.5

            tv_val = float(row.get("turnover_5d", float("nan")))
            win_r  = _rolling_win_rate(trades)
            sp     = float(row.get("rel_spread", 0)) * 100
            yes    = _simulate_llm_votes_v2(z, sp, regime, _stop, _tp, tv_val, win_r)

            day_pnl = 0.0
            if today_stop:
                nav.append(nav[-1]); dates.append(date_i); continue

            if not in_pos and yes >= MIN_YES_VOTES and abs(z) >= entry_z:
                if (i - last_exit) >= 3 and regime != "high_vol":
                    in_pos = True
                    entry_date  = str(date_i)[:10]
                    entry_idx   = i
                    entry_z_val = z
                    direction   = "多股空指" if z > 0 else "空股多指"
                    entry_pnl   = -_COST_RT
                    position_pct = _half_kelly(win_r, _tp / max(_stop, 0.001))

            elif in_pos:
                if i > entry_idx:
                    si = rs_df.index.get_loc(date_i)
                    si_prev = si - 1
                    st_ret = float(stock_cl.iloc[si] / stock_cl.iloc[si_prev] - 1) if si_prev >= 0 else 0.0
                    ix_ret = float(idx_cl.iloc[si] / idx_cl.iloc[si_prev] - 1) if si_prev >= 0 else 0.0
                    hedge_sign = 1 if direction == "多股空指" else -1
                    day_pnl    = hedge_sign * (st_ret - ix_ret)
                    entry_pnl += day_pnl

                hold_d = i - entry_idx
                exit_reason = None
                if   entry_pnl >= _tp:          exit_reason = "take_profit"
                elif entry_pnl <= -_stop:        exit_reason = "stop_loss"
                elif abs(z) <= 0.3:              exit_reason = "signal_close"
                elif hold_d >= 5:                exit_reason = "max_hold"
                elif date_i.weekday() == 4:      exit_reason = "forced_weekend"

                if exit_reason:
                    trades.append(TradeRecord(
                        pair_name=f"{name} vs 上证50", signal_type="strength_hedge",
                        direction=direction, entry_date=entry_date,
                        exit_date=str(date_i)[:10], hold_days=hold_d,
                        entry_zscore=round(entry_z_val, 3), exit_zscore=round(z, 3),
                        pnl_pct=round(entry_pnl * 100, 3), exit_reason=exit_reason,
                        yes_votes=yes, size_pct=round(position_pct, 4),
                        position_pct=round(position_pct, 4),
                        cost_pct=round(_COST_RT * 100, 4),
                    ))
                    consec_losses = consec_losses + 1 if entry_pnl < 0 else 0
                    if consec_losses >= 2:
                        today_stop = True
                    last_exit = i; in_pos = False; entry_pnl = 0.0

            nav.append(nav[-1] * (1 + day_pnl * position_pct))
            dates.append(date_i)

        if len(nav) < 10 or not trades:
            return None
        nav_s = pd.Series(nav[1:], index=dates)
        r = _compile_backtest_result(nav_s, nav_s / nav_s.cummax() - 1, trades, "")
        if not r["success"]:
            return None
        m  = r["metrics"]
        sc = _composite_score(m)
        return SweepResult(
            strategy_type="strength_hedge", name=f"{name} vs 上证50",
            symbol_a=symbol, symbol_b=SSE50_ETF,
            entry_z=entry_z,
            stop_pct="adaptive" if stop_pct is None else f"{stop_pct*100:.1f}%",
            tp_pct="adaptive" if tp_pct is None else f"{tp_pct*100:.1f}%",
            period=period,
            total_return=m["total_return"], ann_return=m["ann_return"],
            sharpe=m["sharpe"], max_drawdown=m["max_drawdown"],
            win_rate=m["win_rate"], total_trades=m["total_trades"],
            profit_factor=m["profit_factor"], avg_hold_days=m["avg_hold_days"],
            avg_cost_pct=m["avg_cost_pct"], avg_position_pct=m["avg_position_pct"],
            score=sc,
        )
    except Exception as e:
        logger.debug(f"_run_strength_backtest_pure({symbol}): {e}")
        return None


# ── 主扫描函数 ────────────────────────────────────────────────────

def sweep_strategies(
    ab_pairs:      list[str] | None = None,
    strength_syms: list[str] | None = None,
    name_map:      dict | None      = None,
    period:        str              = "2y",
    param_grid:    dict | None      = None,
    max_workers:   int              = 8,
    progress_cb:   Callable | None  = None,
) -> list[SweepResult]:
    """
    全局策略扫描优化器。

    流程：
      1. 并发拉取所有标的历史数据（每标的只拉一次）
      2. 在预取数据上并发遍历参数组合（纯计算，无 IO）
      3. 综合评分排序，返回全部有效结果

    Args:
        ab_pairs:      要扫描的 AB 对名称列表，None = 全部 10 对
        strength_syms: 强弱对冲标的列表，None = 跳过
        name_map:      symbol → 中文名映射
        period:        历史数据周期
        param_grid:    参数网格，默认 DEFAULT_PARAM_GRID
        max_workers:   并发线程数
        progress_cb:   进度回调 (done, total) → None

    Returns:
        按综合评分降序排列的 SweepResult 列表
    """
    ab_pairs   = ab_pairs   if ab_pairs   is not None else list(AB_PAIRS.keys())
    name_map   = name_map   or {}
    param_grid = param_grid or DEFAULT_PARAM_GRID

    provider = QlibDataProvider()
    results: list[SweepResult] = []

    # ── Step 1: 并发拉取数据 ──────────────────────────────────────
    ab_data: dict[str, dict]  = {}
    str_data: dict[str, dict] = {}

    logger.info(f"[sweep] 拉取 {len(ab_pairs)} AB对 + {len(strength_syms or [])} 强弱标的 数据…")

    fetch_tasks = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        ab_futs = {pool.submit(_fetch_ab_data, p, period, provider): ("ab", p)
                   for p in ab_pairs}
        str_futs = {}
        if strength_syms:
            str_futs = {pool.submit(_fetch_strength_data, s, period, provider): ("str", s)
                        for s in strength_syms}

        all_futs = {**ab_futs, **str_futs}
        for fut in as_completed(all_futs):
            kind, key = all_futs[fut]
            try:
                data = fut.result()
                if data is not None:
                    if kind == "ab":
                        ab_data[key] = data
                    else:
                        str_data[key] = data
            except Exception as e:
                logger.warning(f"[sweep] 数据拉取失败 {key}: {e}")

    # ── Step 2: 构建计算任务列表 ─────────────────────────────────
    compute_tasks = []
    for pair_name, data in ab_data.items():
        for ez in param_grid["entry_z"]:
            for sp in param_grid["stop_pct"]:
                for tp in param_grid["tp_pct"]:
                    compute_tasks.append(("ab", pair_name, data, ez, sp, tp))

    for sym, data in str_data.items():
        nm = name_map.get(sym, sym)
        for ez in param_grid["entry_z"]:
            for sp in param_grid["stop_pct"]:
                for tp in param_grid["tp_pct"]:
                    compute_tasks.append(("str", sym, data, ez, sp, tp, nm))

    total = len(compute_tasks)
    done  = 0
    logger.info(f"[sweep] 共 {total} 个参数组合，开始并发计算…")

    # ── Step 3: 并发计算（纯 CPU，无 IO）────────────────────────
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        def _submit(task):
            if task[0] == "ab":
                _, name, data, ez, sp, tp = task
                return pool.submit(_run_ab_backtest_pure, data, name, ez, sp, tp, period)
            else:
                _, sym, data, ez, sp, tp, nm = task
                return pool.submit(_run_strength_backtest_pure, data, sym, nm, ez, sp, tp, period)

        fut_map = {_submit(t): t for t in compute_tasks}

        for fut in as_completed(fut_map):
            done += 1
            if progress_cb:
                try:
                    progress_cb(done, total)
                except Exception:
                    pass
            try:
                r = fut.result()
                if r is not None and r.score >= 0:
                    results.append(r)
            except Exception as e:
                logger.debug(f"[sweep] 计算任务失败: {e}")

    results.sort(key=lambda r: r.score, reverse=True)
    logger.info(f"[sweep] 完成，有效结果 {len(results)}/{total}")
    return results


def sweep_results_to_df(results: list[SweepResult]) -> pd.DataFrame:
    """将扫描结果转为 DataFrame，便于展示"""
    if not results:
        return pd.DataFrame()
    rows = []
    for r in results:
        rows.append({
            "类型":      "AB套利" if r.strategy_type == "ab_spread" else "强弱对冲",
            "标的":      r.name,
            "入场Z":     r.entry_z,
            "止损":      r.stop_pct,
            "止盈":      r.tp_pct,
            "综合评分":  round(r.score, 3),
            "年化收益%": round(r.ann_return, 2),
            "Sharpe":    round(r.sharpe, 3),
            "胜率%":     round(r.win_rate, 1),
            "最大回撤%": round(r.max_drawdown, 2),
            "盈利因子":  round(r.profit_factor, 2),
            "交易次数":  r.total_trades,
            "均持仓日":  round(r.avg_hold_days, 1),
            "均仓位%":   round(r.avg_position_pct * 100, 1),
            "每笔成本%": round(r.avg_cost_pct, 3),
            "A标的":     r.symbol_a,
            "B标的":     r.symbol_b,
        })
    return pd.DataFrame(rows)
