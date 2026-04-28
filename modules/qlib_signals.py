# -*- coding: utf-8 -*-
"""
Qlib 数据与信号模块
- 优先使用真实 Qlib；不可用时降级到 yfinance 同等实现
- 输出结构化套利信号列表，供 LLM 智能体决策
"""

import logging
import warnings
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ── Qlib 可选依赖 ──────────────────────────────────────────────────
try:
    import qlib
    from qlib.data import D as QlibD
    _QLIB_OK = True
except ImportError:
    _QLIB_OK = False

# ══════════════════════════════════════════════════════════════════
# 常量
# ══════════════════════════════════════════════════════════════════

AB_PAIRS = {
    "招商银行":  ("600036.SS", "900940.SS", "USD"),
    "中国石化":  ("600028.SS", "900914.SS", "USD"),
    "上汽集团":  ("600104.SS", "900901.SS", "USD"),
    "上港集团":  ("600018.SS", "900938.SS", "USD"),
    "大众交通":  ("600611.SS", "900902.SS", "USD"),
    "友谊股份":  ("600827.SS", "900929.SS", "USD"),
    "南玻A":     ("000012.SZ", "200012.SZ", "HKD"),
    "深赤湾A":   ("000022.SZ", "200022.SZ", "HKD"),
    "深振业A":   ("000006.SZ", "200006.SZ", "HKD"),
    "深物业A":   ("000011.SZ", "200011.SZ", "HKD"),
}
SSE50_ETF      = "510050.SS"
FX_TICKERS     = {"USD": "USDCNY=X", "HKD": "HKDCNY=X"}
MIN_TURNOVER   = 5_000_0000   # 5000万元
AB_ZSCORE_LO   = 1.2          # AB信号低阈值
AB_ZSCORE_HI   = 1.5          # AB信号高阈值（更确定）
STR_PCT_LO     = 0.03         # 强弱动量低阈值 3%
STR_PCT_HI     = 0.06         # 强弱动量高阈值 6%


# ══════════════════════════════════════════════════════════════════
# 数据提供层（Qlib / yfinance 双实现）
# ══════════════════════════════════════════════════════════════════

class QlibDataProvider:
    """
    统一数据接口。
    当 Qlib 已初始化时使用 D.features()；否则使用 yfinance。
    """

    def __init__(self, qlib_uri: str = "~/.qlib/qlib_data/cn_data"):
        self.use_qlib = False
        if _QLIB_OK:
            try:
                qlib.init(provider_uri=qlib_uri, region="cn")
                self.use_qlib = True
                logger.info("Qlib 初始化成功")
            except Exception as e:
                logger.warning(f"Qlib 初始化失败，降级 yfinance: {e}")

    # ── 统一接口 ──────────────────────────────────────────────────

    def get_close(self, symbol: str, period: str = "2y") -> pd.Series:
        """返回日收盘价 Series，index=DatetimeIndex，无 tz"""
        if self.use_qlib:
            return self._qlib_close(symbol, period)
        return self._yf_close(symbol, period)

    def get_volume_turnover(self, symbol: str, period: str = "60d") -> pd.DataFrame:
        """返回 DataFrame(volume, turnover_cny)"""
        if self.use_qlib:
            return self._qlib_turnover(symbol, period)
        return self._yf_turnover(symbol, period)

    def get_fx(self, ccy: str) -> float:
        """1外币 = ? 人民币"""
        try:
            df = yf.Ticker(FX_TICKERS.get(ccy, "USDCNY=X")).history(period="5d")
            return float(df["Close"].dropna().iloc[-1])
        except Exception:
            return {"USD": 7.25, "HKD": 0.93}.get(ccy, 1.0)

    # ── yfinance 实现 ──────────────────────────────────────────────

    def _yf_close(self, symbol: str, period: str) -> pd.Series:
        try:
            df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
            s = df["Close"].dropna()
            if hasattr(s.index, "tz") and s.index.tz:
                s.index = s.index.tz_localize(None)
            s.index = pd.to_datetime(s.index)
            return s.sort_index()
        except Exception as e:
            logger.warning(f"_yf_close({symbol}): {e}")
            return pd.Series(dtype=float)

    def _yf_turnover(self, symbol: str, period: str) -> pd.DataFrame:
        try:
            df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
            if hasattr(df.index, "tz") and df.index.tz:
                df.index = df.index.tz_localize(None)
            df.index = pd.to_datetime(df.index)
            result = pd.DataFrame({
                "volume":       df["Volume"],
                "turnover_cny": df["Close"] * df["Volume"],
            }).dropna()
            return result.sort_index()
        except Exception as e:
            logger.warning(f"_yf_turnover({symbol}): {e}")
            return pd.DataFrame()

    # ── Qlib 实现 ─────────────────────────────────────────────────

    def _qlib_close(self, symbol: str, period: str) -> pd.Series:
        try:
            days = int(period.replace("y", "")) * 365 if "y" in period else int(period.replace("d", ""))
            end  = datetime.today().strftime("%Y-%m-%d")
            start = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")
            qsym = self._to_qlib_sym(symbol)
            df   = QlibD.features([qsym], ["$close"], start_time=start, end_time=end)
            s    = df.loc[qsym]["$close"].dropna()
            s.index = pd.to_datetime(s.index)
            return s
        except Exception as e:
            logger.debug(f"Qlib close fallback: {e}")
            return self._yf_close(symbol, period)

    def _qlib_turnover(self, symbol: str, period: str) -> pd.DataFrame:
        try:
            days = int(period.replace("d", "")) if "d" in period else 60
            end  = datetime.today().strftime("%Y-%m-%d")
            start = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")
            qsym = self._to_qlib_sym(symbol)
            df   = QlibD.features([qsym], ["$volume", "$close"], start_time=start, end_time=end)
            sub  = df.loc[qsym].dropna()
            result = pd.DataFrame({
                "volume":       sub["$volume"],
                "turnover_cny": sub["$volume"] * sub["$close"],
            })
            result.index = pd.to_datetime(result.index)
            return result
        except Exception as e:
            logger.debug(f"Qlib turnover fallback: {e}")
            return self._yf_turnover(symbol, period)

    @staticmethod
    def _to_qlib_sym(yf_sym: str) -> str:
        """600519.SS → sh600519，000858.SZ → sz000858"""
        code, exch = yf_sym.split(".")
        prefix = "sh" if exch == "SS" else "sz"
        return f"{prefix}{code}"


# ══════════════════════════════════════════════════════════════════
# 因子计算库
# ══════════════════════════════════════════════════════════════════

class FactorLibrary:
    """计算所有需要的因子"""

    @staticmethod
    def ab_ratio_factor(a_close: pd.Series, b_close: pd.Series,
                        fx_rate: float, window: int = 60) -> pd.DataFrame:
        """
        AB股比价因子
        ratio    = a_price / (b_price * fx_rate)
        zscore   = (ratio - rolling_mean) / rolling_std
        spread%  = (ratio / mean - 1) * 100
        """
        df = pd.DataFrame({"a": a_close, "b": b_close}).dropna()
        df["ratio"]      = df["a"] / (df["b"] * fx_rate)
        df["ratio_mean"] = df["ratio"].rolling(window, min_periods=20).mean()
        df["ratio_std"]  = df["ratio"].rolling(window, min_periods=20).std()
        df["ab_zscore"]  = (df["ratio"] - df["ratio_mean"]) / df["ratio_std"].clip(lower=1e-9)
        df["ab_spread_pct"] = (df["ratio"] / df["ratio_mean"].clip(lower=1e-9) - 1) * 100
        df["ab_corr_20d"]   = (df["a"].pct_change().rolling(20)
                                .corr(df["b"].pct_change()))
        return df

    @staticmethod
    def relative_momentum_factor(stock: pd.Series, index: pd.Series,
                                  ret_window: int = 20,
                                  signal_window: int = 60) -> pd.DataFrame:
        """
        个股 vs 指数强弱动量
        rel_spread   = stock_ret_N - index_ret_N
        rel_zscore   = (rel_spread - rolling_mean) / rolling_std
        """
        df = pd.DataFrame({"stock": stock, "index": index}).dropna()
        df["stock_ret"] = df["stock"].pct_change(ret_window)
        df["index_ret"] = df["index"].pct_change(ret_window)
        df["rel_spread"]      = df["stock_ret"] - df["index_ret"]
        df["spread_mean"]     = df["rel_spread"].rolling(signal_window, min_periods=20).mean()
        df["spread_std"]      = df["rel_spread"].rolling(signal_window, min_periods=20).std()
        df["rel_zscore"]      = (df["rel_spread"] - df["spread_mean"]) / df["spread_std"].clip(lower=1e-9)
        df["corr_20d"]        = (df["stock"].pct_change()
                                 .rolling(20).corr(df["index"].pct_change()))
        # 波动率（用于风控）
        df["stock_vol_20d"]   = df["stock"].pct_change().rolling(20).std() * np.sqrt(252)
        df["index_vol_20d"]   = df["index"].pct_change().rolling(20).std() * np.sqrt(252)
        return df.dropna(subset=["rel_zscore"])

    @staticmethod
    def liquidity_factor(turnover_df: pd.DataFrame,
                          window: int = 5,
                          min_turnover: float = MIN_TURNOVER) -> pd.DataFrame:
        """
        流动性因子：近 N 日平均日成交额
        is_liquid = avg_turnover_5d > min_turnover
        """
        df = turnover_df.copy()
        df["avg_turnover_5d"] = df["turnover_cny"].rolling(window, min_periods=1).mean()
        df["is_liquid"]       = df["avg_turnover_5d"] > min_turnover
        return df

    @staticmethod
    def market_regime(index_close: pd.Series) -> pd.DataFrame:
        """
        大盘环境因子
        realized_vol_10d  = 10日年化波动率
        trend_20d         = 20日收益
        regime            = 'low_vol'/'high_vol'/'trending'/'oscillating'
        """
        df = pd.DataFrame({"close": index_close})
        df["daily_ret"]        = df["close"].pct_change()
        df["realized_vol_10d"] = df["daily_ret"].rolling(10).std() * np.sqrt(252)
        df["trend_20d"]        = df["close"].pct_change(20)
        df["ma5"]              = df["close"].rolling(5).mean()
        df["ma20"]             = df["close"].rolling(20).mean()

        def _regime(row):
            if pd.isna(row["realized_vol_10d"]):
                return "unknown"
            if row["realized_vol_10d"] > 0.30:
                return "high_vol"
            if abs(row["trend_20d"]) > 0.05:
                return "trending"
            if row["realized_vol_10d"] < 0.15:
                return "low_vol"
            return "oscillating"

        df["regime"] = df.apply(_regime, axis=1)
        return df.dropna(subset=["regime"])


# ══════════════════════════════════════════════════════════════════
# 流动性过滤器
# ══════════════════════════════════════════════════════════════════

class LiquidityFilter:

    def __init__(self, provider: QlibDataProvider):
        self.dp = provider
        self._cache: dict[str, bool] = {}

    def is_liquid(self, symbol: str, min_turnover: float = MIN_TURNOVER) -> bool:
        if symbol in self._cache:
            return self._cache[symbol]
        try:
            tv = self.dp.get_volume_turnover(symbol, period="10d")
            if tv.empty:
                return False
            avg = tv["turnover_cny"].mean()
            result = avg > min_turnover
            self._cache[symbol] = result
            return result
        except Exception:
            return True  # 无法判断时放行，交由 LLM 风控裁决

    def clear_cache(self):
        self._cache.clear()


# ══════════════════════════════════════════════════════════════════
# 结构化信号
# ══════════════════════════════════════════════════════════════════

@dataclass
class ArbitrageSignal:
    """Qlib 输出的单个套利信号"""
    signal_type:   str         # "ab_spread" | "strength_hedge"
    pair_name:     str         # 可读名称
    long_sym:      str         # 做多标的代码
    short_sym:     str         # 做空标的代码
    direction:     str         # "多A空B" | "空A多B" | "多股空指" | "空股多指"
    trigger_price_long:  float
    trigger_price_short: float
    zscore:        float       # 信号强度
    spread_pct:    float       # 价差偏离%
    confidence:    str         # "low"/"medium"/"high"
    liquidity_ok:  bool
    corr_20d:      float
    # 额外的定量上下文（供 LLM 使用）
    stock_vol:     float = 0.0
    index_vol:     float = 0.0
    vol_ratio:     float = 0.0   # stock_vol / index_vol，衡量个股异动程度
    market_regime: str = "unknown"
    avg_turnover_m: float = 0.0  # 单位：百万元
    # 建议仓位（Qlib 层初算，LLM 可调整）
    suggested_position_pct: float = 0.10
    stop_loss_pct:  float = 0.015
    take_profit_pct: float = 0.035
    # 时间戳
    generated_at:  str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


# ══════════════════════════════════════════════════════════════════
# 信号生成器
# ══════════════════════════════════════════════════════════════════

class SignalGenerator:
    """
    整合所有因子，产出结构化套利信号列表
    AB信号：|zscore| ∈ [AB_ZSCORE_LO, ∞)
    强弱信号：|rel_spread| ∈ [STR_PCT_LO, ∞)
    """

    def __init__(self, provider: QlibDataProvider):
        self.dp    = provider
        self.liq   = LiquidityFilter(provider)
        self.fl    = FactorLibrary()

    def scan_ab_signals(self,
                         period: str = "1y",
                         entry_z: float = AB_ZSCORE_LO) -> list[ArbitrageSignal]:
        signals = []
        index_s = self.dp.get_close(SSE50_ETF, period)
        regime_df = self.fl.market_regime(index_s) if not index_s.empty else pd.DataFrame()
        regime_now = regime_df["regime"].iloc[-1] if not regime_df.empty else "unknown"

        for name, (a_sym, b_sym, ccy) in AB_PAIRS.items():
            try:
                fx     = self.dp.get_fx(ccy)
                a_cl   = self.dp.get_close(a_sym, period)
                b_cl   = self.dp.get_close(b_sym, period)
                if len(a_cl) < 60 or len(b_cl) < 60:
                    continue

                ab_df  = self.fl.ab_ratio_factor(a_cl, b_cl, fx)
                latest = ab_df.iloc[-1]
                z      = latest["ab_zscore"]
                if pd.isna(z) or abs(z) < entry_z:
                    continue

                # 流动性检查
                liq_a = self.liq.is_liquid(a_sym)
                liq_b = self.liq.is_liquid(b_sym, min_turnover=1_000_000)  # B股宽松

                # 仓位建议（z越大越大，上限15%单腿）
                base_pct = min(0.15, 0.05 + abs(z) * 0.03)
                # 止损：基于近期波动率
                daily_vol = ab_df["a"].pct_change().std()
                stop_pct  = max(0.01, min(0.025, daily_vol * 2))

                direction = "空A多B" if z > 0 else "多A空B"
                long_sym  = b_sym if z > 0 else a_sym
                short_sym = a_sym if z > 0 else b_sym
                long_px   = float(b_cl.iloc[-1]) if z > 0 else float(a_cl.iloc[-1])
                short_px  = float(a_cl.iloc[-1]) if z > 0 else float(b_cl.iloc[-1])

                # 成交额（百万）
                tv_a = self.dp.get_volume_turnover(a_sym, "10d")
                avg_tv = tv_a["turnover_cny"].mean() / 1e6 if not tv_a.empty else 0

                confidence = "high" if abs(z) >= AB_ZSCORE_HI else "medium"

                signals.append(ArbitrageSignal(
                    signal_type="ab_spread",
                    pair_name=name,
                    long_sym=long_sym,
                    short_sym=short_sym,
                    direction=direction,
                    trigger_price_long=long_px,
                    trigger_price_short=short_px,
                    zscore=round(z, 3),
                    spread_pct=round(float(latest["ab_spread_pct"]), 2),
                    confidence=confidence,
                    liquidity_ok=(liq_a and liq_b),
                    corr_20d=round(float(latest["ab_corr_20d"]) if not pd.isna(latest["ab_corr_20d"]) else 0, 3),
                    stock_vol=round(float(ab_df["a"].pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)), 4),
                    vol_ratio=round(float(ab_df["a"].pct_change().rolling(20).std().iloc[-1] /
                                         max(ab_df["index"].pct_change().rolling(20).std().iloc[-1], 1e-6)), 3),
                    market_regime=regime_now,
                    avg_turnover_m=round(avg_tv, 1),
                    suggested_position_pct=round(base_pct, 3),
                    stop_loss_pct=round(stop_pct, 4),
                    take_profit_pct=round(stop_pct * 2.5, 4),
                ))
            except Exception as e:
                logger.debug(f"scan_ab {name}: {e}")

        signals.sort(key=lambda s: abs(s.zscore), reverse=True)
        return signals

    def scan_strength_signals(self,
                               symbols: list[str],
                               name_map: dict,
                               period: str = "1y",
                               entry_z: float = 1.5) -> list[ArbitrageSignal]:
        signals = []
        index_s   = self.dp.get_close(SSE50_ETF, period)
        if index_s.empty or len(index_s) < 60:
            return []

        regime_df = self.fl.market_regime(index_s)
        regime_now = regime_df["regime"].iloc[-1] if not regime_df.empty else "unknown"
        idx_px     = float(index_s.iloc[-1])

        for sym in symbols:
            try:
                stock_s = self.dp.get_close(sym, period)
                if len(stock_s) < 60:
                    continue

                rs_df  = self.fl.relative_momentum_factor(stock_s, index_s)
                latest = rs_df.iloc[-1]
                z      = latest["rel_zscore"]
                spread = latest["rel_spread"] * 100

                if pd.isna(z) or abs(z) < entry_z:
                    continue
                if abs(spread) < STR_PCT_LO * 100:
                    continue

                liq_ok = self.liq.is_liquid(sym)
                tv_df  = self.dp.get_volume_turnover(sym, "10d")
                avg_tv = tv_df["turnover_cny"].mean() / 1e6 if not tv_df.empty else 0

                direction = "多股空指" if z > 0 else "空股多指"
                long_sym  = sym      if z > 0 else SSE50_ETF
                short_sym = SSE50_ETF if z > 0 else sym
                long_px   = float(stock_s.iloc[-1]) if z > 0 else idx_px
                short_px  = idx_px if z > 0 else float(stock_s.iloc[-1])

                stock_vol = float(latest["stock_vol_20d"]) if not pd.isna(latest["stock_vol_20d"]) else 0
                idx_vol   = float(latest["index_vol_20d"]) if not pd.isna(latest["index_vol_20d"]) else 0
                stop_pct  = max(0.012, min(0.025, stock_vol / np.sqrt(252) * 2))
                base_pct  = min(0.15, 0.05 + abs(z) * 0.025)
                confidence = "high" if abs(spread) >= STR_PCT_HI * 100 else "medium"

                signals.append(ArbitrageSignal(
                    signal_type="strength_hedge",
                    pair_name=f"{name_map.get(sym, sym)} vs 上证50",
                    long_sym=long_sym,
                    short_sym=short_sym,
                    direction=direction,
                    trigger_price_long=long_px,
                    trigger_price_short=short_px,
                    zscore=round(z, 3),
                    spread_pct=round(spread, 2),
                    confidence=confidence,
                    liquidity_ok=liq_ok,
                    corr_20d=round(float(latest["corr_20d"]) if not pd.isna(latest["corr_20d"]) else 0, 3),
                    stock_vol=round(stock_vol, 4),
                    index_vol=round(idx_vol, 4),
                    vol_ratio=round(stock_vol / max(idx_vol, 1e-6), 3),
                    market_regime=regime_now,
                    avg_turnover_m=round(avg_tv, 1),
                    suggested_position_pct=round(base_pct, 3),
                    stop_loss_pct=round(stop_pct, 4),
                    take_profit_pct=round(stop_pct * 2.5, 4),
                ))
            except Exception as e:
                logger.debug(f"scan_strength {sym}: {e}")

        signals.sort(key=lambda s: abs(s.zscore), reverse=True)
        return signals
