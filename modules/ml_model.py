# -*- coding: utf-8 -*-
"""
机器学习预测模块
算法：LightGBM（主）+ XGBoost（辅）+ 逻辑回归（基线）三模型加权集成
目标：预测未来3日/5日价格趋势（上涨/震荡/下跌）及其概率
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════
# 特征工程
# ══════════════════════════════════════════════════════════════════

def prepare_features(df: pd.DataFrame,
                     global_data: dict = None,
                     sector_flow_data: dict = None,
                     macro_data: dict = None,
                     intraday_df: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """
    从已含技术指标的 DataFrame 中提取机器学习特征。

    macro_data（推荐）: build_macro_features() 的输出，包含：
      政策因子: policy_net, policy_bull, policy_bear
      商品因子: commodity_avg_chg, commodity_energy_chg, commodity_metal_chg, commodity_agri_chg
      全球市场: us_chg, hk_chg, jp_chg, vix, usd_chg
      板块流向: sector_net_flow, sector_net_flow_pct, sector_avg_chg, sector_rank_pct
    """
    if df.empty or len(df) < 30:
        return pd.DataFrame()

    if macro_data is None:
        macro_data = {}
        gd = global_data or {}
        us_vals = [gd[n]["change_pct"] for n in ("标普500", "纳斯达克")
                   if n in gd and gd[n].get("change_pct") is not None]
        import numpy as _np
        macro_data["us_chg"]  = float(_np.mean(us_vals)) if us_vals else 0.0
        macro_data["hk_chg"]  = float(gd.get("恒生指数", {}).get("change_pct") or 0.0)
        macro_data["jp_chg"]  = float(gd.get("日经225",  {}).get("change_pct") or 0.0)
        macro_data["vix"]     = 20.0
        macro_data["usd_chg"] = 0.0
        macro_data["policy_net"]  = 0.0
        macro_data["policy_bull"] = 0.0
        macro_data["policy_bear"] = 0.0
        macro_data["commodity_avg_chg"]    = 0.0
        macro_data["commodity_energy_chg"] = 0.0
        macro_data["commodity_metal_chg"]  = 0.0
        macro_data["commodity_agri_chg"]   = 0.0
        sf = sector_flow_data or {}
        macro_data["sector_net_flow"]     = float(sf.get("net_flow",     0.0) or 0.0)
        macro_data["sector_net_flow_pct"] = float(sf.get("net_flow_pct", 0.0) or 0.0)
        macro_data["sector_avg_chg"]      = float(sf.get("avg_chg",      0.0) or 0.0)
        macro_data["sector_rank_pct"]     = float(sf.get("rank_pct",     0.5) or 0.5)

    ft = pd.DataFrame(index=df.index)

    # ─── 价格变化率 ───────────────────────────────────────────────
    ft["ret_1d"]  = df["close"].pct_change(1)
    ft["ret_3d"]  = df["close"].pct_change(3)
    ft["ret_5d"]  = df["close"].pct_change(5)
    ft["ret_10d"] = df["close"].pct_change(10)
    ft["ret_20d"] = df["close"].pct_change(20)

    # ─── 价格相对均线位置 ─────────────────────────────────────────
    for ma in ["ma5", "ma10", "ma20", "ma60", "ma120"]:
        if ma in df.columns:
            ft[f"dist_{ma}"] = df["close"] / df[ma].replace(0, np.nan) - 1

    # ─── 均线斜率（趋势方向） ─────────────────────────────────────
    if "ma5" in df.columns:
        ft["ma5_slope"]  = df["ma5"].pct_change(2)
    if "ma20" in df.columns:
        ft["ma20_slope"] = df["ma20"].pct_change(3)
    if "ma60" in df.columns:
        ft["ma60_slope"] = df["ma60"].pct_change(5)

    # ─── 均线多头排列 ─────────────────────────────────────────────
    if "ma5" in df.columns and "ma10" in df.columns and "ma20" in df.columns:
        ft["bull_align_short"] = ((df["ma5"] > df["ma10"]) &
                                  (df["close"] > df["ma5"])).astype(int)
    if "ma20" in df.columns and "ma60" in df.columns:
        ft["bull_align"] = ((df["ma20"] > df["ma60"]) &
                            (df["close"] > df["ma20"])).astype(int)

    # ─── 均线金叉/死叉（短期 MA5/MA20） ──────────────────────────
    if "ma5" in df.columns and "ma20" in df.columns:
        cross_up   = (df["ma5"] > df["ma20"]) & (df["ma5"].shift(1) <= df["ma20"].shift(1))
        cross_down = (df["ma5"] < df["ma20"]) & (df["ma5"].shift(1) >= df["ma20"].shift(1))
        ft["ma_cross_up"]   = cross_up.astype(int)
        ft["ma_cross_down"] = cross_down.astype(int)
        # 距上次金叉/死叉的天数（最多20天截断，避免过大值）
        days_since_up   = cross_up.astype(int).replace(0, np.nan).ffill().fillna(20)
        days_since_down = cross_down.astype(int).replace(0, np.nan).ffill().fillna(20)
        ft["days_since_golden"] = np.minimum((~cross_up).cumsum() - (~cross_up).cumsum().where(cross_up).ffill().fillna(0), 20)
        ft["days_since_dead"]   = np.minimum((~cross_down).cumsum() - (~cross_down).cumsum().where(cross_down).ffill().fillna(0), 20)

    # ─── MACD ─────────────────────────────────────────────────────
    if "macd" in df.columns:
        ft["macd"]            = df["macd"]
        ft["macd_hist"]       = df["macd_hist"]
        ft["macd_above_sig"]  = (df["macd"] > df["macd_signal"]).astype(int)
        ft["macd_pos"]        = (df["macd"] > 0).astype(int)
        ft["macd_hist_chg"]   = df["macd_hist"].diff()
        ft["macd_hist_accel"] = df["macd_hist"].diff().diff()  # 柱状图加速度
    if "macd_cross_up" in df.columns:
        ft["macd_cross_up"]   = df["macd_cross_up"]
        ft["macd_cross_down"] = df["macd_cross_down"]

    # ─── RSI ──────────────────────────────────────────────────────
    for rsi_col in ["rsi6", "rsi14"]:
        if rsi_col in df.columns:
            ft[rsi_col] = df[rsi_col]
    if "rsi14" in df.columns:
        ft["rsi_ob"] = (df["rsi14"] > 70).astype(int)
        ft["rsi_os"] = (df["rsi14"] < 30).astype(int)

    # ─── BOLL ─────────────────────────────────────────────────────
    if "boll_pct_b" in df.columns:
        ft["boll_pct_b"] = df["boll_pct_b"]
    if "boll_width" in df.columns:
        ft["boll_width"] = df["boll_width"]

    # ─── KDJ ──────────────────────────────────────────────────────
    if "kdj_k" in df.columns:
        ft["kdj_k"]  = df["kdj_k"]
        ft["kdj_j"]  = df["kdj_j"]
        ft["kdj_ob"] = (df["kdj_k"] > 80).astype(int)
        ft["kdj_os"] = (df["kdj_k"] < 20).astype(int)

    # ─── CCI ──────────────────────────────────────────────────────
    if "cci" in df.columns:
        ft["cci"]    = df["cci"]
        ft["cci_ob"] = (df["cci"] >  100).astype(int)
        ft["cci_os"] = (df["cci"] < -100).astype(int)

    # ─── K线形态 ─────────────────────────────────────────────────
    if "body_pct" in df.columns:
        ft["body_pct"] = df["body_pct"]
    if "is_bull" in df.columns:
        ft["is_bull"]      = df["is_bull"]
        ft["bull_streak"]  = df["is_bull"].rolling(3).sum()   # 连续3日阳线数

    # ─── 相对强弱（个股 vs 板块）────────────────────────────────
    sector_avg = float(macro_data.get("sector_avg_chg", 0.0) or 0.0)
    ft["rel_str_1d"] = ft["ret_1d"] - sector_avg          # 相对板块1日超额
    ft["rel_str_3d"] = ft["ret_3d"] - sector_avg * 3      # 相对板块3日超额（粗估）

    # ─── 价量背离 ────────────────────────────────────────────────
    if "volume" in df.columns:
        vol_chg = df["volume"].pct_change(1)
        ret_1d  = df["close"].pct_change(1)
        ft["pv_div_bull"] = ((ret_1d < 0) & (vol_chg > 0.2)).astype(int)  # 价跌量增（潜在反转）
        ft["pv_div_bear"] = ((ret_1d > 0) & (vol_chg < -0.2)).astype(int) # 价涨量缩（动能衰竭）

    # ─── 成交量 ───────────────────────────────────────────────────
    if "vol_ratio" in df.columns:
        ft["vol_ratio"]    = df["vol_ratio"]
        ft["vol_expand"]   = (df["vol_ratio"] > 1.5).astype(int)   # 放量信号
        ft["vol_shrink"]   = (df["vol_ratio"] < 0.7).astype(int)   # 缩量信号
    if "volume" in df.columns:
        ft["vol_ret_1d"]   = df["volume"].pct_change(1)
        ft["vol_ret_5d"]   = df["volume"].pct_change(5)
    if "amount" in df.columns:
        ft["amount_ratio"] = df["amount"] / df["amount"].rolling(5).mean().replace(0, np.nan)

    # ─── OBV ──────────────────────────────────────────────────────
    if "obv" in df.columns:
        ft["obv_slope"]   = df["obv"].pct_change(5)
        ft["obv_vs_price"] = df["obv"].pct_change(5) - df["close"].pct_change(5)  # OBV与价格背离

    # ─── 近期高低点位置 ──────────────────────────────────────────
    ft["pct_from_high_20d"] = df["close"] / df["high"].rolling(20).max().replace(0, np.nan) - 1
    ft["pct_from_low_20d"]  = df["close"] / df["low"].rolling(20).min().replace(0, np.nan) - 1
    ft["near_high_20d"]     = (ft["pct_from_high_20d"] > -0.02).astype(int)  # 距20日高点2%内
    ft["near_low_20d"]      = (ft["pct_from_low_20d"]  < 0.02).astype(int)   # 距20日低点2%内

    # ─── 波动率 ───────────────────────────────────────────────────
    ft["vol5d"]  = df["close"].pct_change().rolling(5).std()
    ft["vol10d"] = df["close"].pct_change().rolling(10).std()
    ft["hl_pct"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)

    # ─── ATR ──────────────────────────────────────────────────────
    if "atr14" in df.columns:
        ft["atr_pct"] = df["atr14"] / df["close"].replace(0, np.nan)

    # ─── 全球市场因子 ─────────────────────────────────────────────
    ft["us_chg"]  = float(macro_data.get("us_chg",  0.0) or 0.0)
    ft["hk_chg"]  = float(macro_data.get("hk_chg",  0.0) or 0.0)
    ft["jp_chg"]  = float(macro_data.get("jp_chg",  0.0) or 0.0)
    ft["vix"]     = float(macro_data.get("vix",    20.0) or 20.0)
    ft["usd_chg"] = float(macro_data.get("usd_chg", 0.0) or 0.0)

    # ─── 板块资金流向因子 ─────────────────────────────────────────
    ft["sector_net_flow"]     = float(macro_data.get("sector_net_flow",     0.0) or 0.0)
    ft["sector_net_flow_pct"] = float(macro_data.get("sector_net_flow_pct", 0.0) or 0.0)
    ft["sector_avg_chg"]      = float(macro_data.get("sector_avg_chg",      0.0) or 0.0)
    ft["sector_rank_pct"]     = float(macro_data.get("sector_rank_pct",     0.5) or 0.5)

    # ─── 政策时间衰减因子 ─────────────────────────────────────────
    ft["policy_net"]  = float(macro_data.get("policy_net",  0.0) or 0.0)
    ft["policy_bull"] = float(macro_data.get("policy_bull", 0.0) or 0.0)
    ft["policy_bear"] = float(macro_data.get("policy_bear", 0.0) or 0.0)

    # ─── 大宗商品/期货因子 ────────────────────────────────────────
    ft["commodity_avg_chg"]    = float(macro_data.get("commodity_avg_chg",    0.0) or 0.0)
    ft["commodity_energy_chg"] = float(macro_data.get("commodity_energy_chg", 0.0) or 0.0)
    ft["commodity_metal_chg"]  = float(macro_data.get("commodity_metal_chg",  0.0) or 0.0)
    ft["commodity_agri_chg"]   = float(macro_data.get("commodity_agri_chg",   0.0) or 0.0)

    # ─── 5分线尾盘因子（可选，最近~90天有数据，历史行为 NaN→0）────
    if intraday_df is not None and not intraday_df.empty:
        intra_cols = [
            "intra_morning_ret", "intra_afternoon_ret",
            "intra_tail_30m_ret", "intra_tail_60m_ret",
            "intra_pm_vs_am", "intra_tail_vol_pct",
            "intra_vol_trend", "intra_up_bar_ratio",
        ]
        for col in intra_cols:
            if col in intraday_df.columns:
                ft[col] = intraday_df[col].reindex(ft.index)

    ft = ft.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[c for c in ft.columns if not c.startswith("intra_")]
    )
    # 5分线特征缺失处补0（历史日期无5分线数据）
    intra_cols_present = [c for c in ft.columns if c.startswith("intra_")]
    if intra_cols_present:
        ft[intra_cols_present] = ft[intra_cols_present].fillna(0.0)
    return ft


def _make_labels(df: pd.DataFrame, n_days: int, threshold: float = 0.02) -> pd.Series:
    """
    生成分类标签：future return > +threshold => 2(上涨)，< -threshold => 0(下跌)，else => 1(震荡)
    """
    future = df["close"].pct_change(n_days).shift(-n_days)
    lbl = pd.Series(1, index=df.index, dtype=int)
    lbl[future >  threshold] = 2
    lbl[future < -threshold] = 0
    return lbl


def _make_binary_label(df: pd.DataFrame, n_days: int = 1, threshold: float = 0.02) -> pd.Series:
    """
    生成二分类标签：未来 n_days 涨幅 > threshold => 1(涨超)，否则 => 0
    用于预测明日涨幅超过 2% 的概率
    """
    future = df["close"].pct_change(n_days).shift(-n_days)
    return (future > threshold).astype(int)


# ══════════════════════════════════════════════════════════════════
# 模型构建辅助
# ══════════════════════════════════════════════════════════════════

def _build_lgb(n_classes: int):
    """构建 LightGBM 分类器"""
    import lightgbm as lgb
    return lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _build_xgb(n_classes: int):
    """构建 XGBoost 分类器"""
    import xgboost as xgb
    return xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
        num_class=n_classes if n_classes > 2 else None,
        objective="multi:softprob" if n_classes > 2 else "binary:logistic",
    )


def _fit_with_early_stop(model, X_train, y_train, X_val, y_val):
    """带早停训练 LGB / XGB，其他模型直接 fit"""
    name = type(model).__name__
    try:
        if "LGBM" in name:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    __import__("lightgbm").early_stopping(50, verbose=False),
                    __import__("lightgbm").log_evaluation(-1),
                ],
            )
        elif "XGB" in name:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            model.set_params(n_estimators=model.best_iteration or model.n_estimators)
        else:
            model.fit(X_train, y_train)
    except Exception as e:
        logger.debug(f"早停训练异常，退化为普通 fit: {e}")
        model.fit(X_train, y_train)
    return model


def _ensemble_proba(models_weights, X, classes):
    """加权集成多模型概率，返回 shape (n_samples, n_classes) 数组"""
    result = None
    total_w = 0.0
    for model, w in models_weights:
        try:
            p = model.predict_proba(X)
            # 对齐 classes 顺序
            mc = list(model.classes_)
            if mc != list(classes):
                aligned = np.zeros((p.shape[0], len(classes)))
                for i, c in enumerate(classes):
                    if c in mc:
                        aligned[:, i] = p[:, mc.index(c)]
                p = aligned
            result = p * w if result is None else result + p * w
            total_w += w
        except Exception:
            pass
    return result / total_w if (result is not None and total_w > 0) else None


# ══════════════════════════════════════════════════════════════════
# 模型封装类
# ══════════════════════════════════════════════════════════════════

class QuantMLModel:
    """
    量化机器学习预测类
    架构：LightGBM(50%) + XGBoost(30%) + LogisticRegression(20%) 三模型集成
    每个股票独立持有一个实例（通过 symbol 区分存储路径）
    """

    LABEL_MAP = {0: "下跌", 1: "震荡", 2: "上涨"}
    # 集成权重：LGB / XGB / LR
    WEIGHTS = {"lgb": 0.50, "xgb": 0.30, "lr": 0.20}

    def __init__(self, symbol: str):
        self.symbol       = symbol
        self.lgb3         = None   # LightGBM-3日三分类
        self.lgb5         = None   # LightGBM-5日三分类
        self.xgb3         = None   # XGBoost-3日三分类
        self.xgb5         = None   # XGBoost-5日三分类
        self.lr3          = None   # LogisticRegression-3日
        self.lr5          = None   # LogisticRegression-5日
        self.lgb1d        = None   # LightGBM-明日涨超2%二分类
        self.xgb1d        = None   # XGBoost-明日涨超2%二分类
        self.lr1d         = None   # LogisticRegression-明日涨超2%
        self.scaler       = StandardScaler()
        self.feat_names   = []
        self.classes_     = np.array([0, 1, 2])
        self.last_trained = None
        self.acc_1m       = None   # 3日 OOS 准确率
        self.acc_3m       = None   # 5日 OOS 准确率
        self.acc_1d       = None   # 明日涨超2% OOS AUC
        self.oos_samples  = 0

    # ── 训练 ─────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame,
              global_data: dict = None,
              sector_flow_data: dict = None,
              macro_data: dict = None) -> dict:
        if len(df) < 100:
            return {"success": False, "message": "数据不足（需要 ≥100 条）"}

        try:
            # 获取5分线尾盘因子（失败不阻断训练）
            intraday_df = None
            try:
                from modules.data_fetcher import fetch_intraday_daily_features
                intraday_df = fetch_intraday_daily_features(self.symbol)
            except Exception:
                pass

            X = prepare_features(df, global_data, sector_flow_data, macro_data, intraday_df)
            if X.empty:
                return {"success": False, "message": "特征提取为空"}

            # 加载最优特征子集（如果存在）
            try:
                from modules.factor_analyzer import load_optimal_features
                optimal_feats = load_optimal_features()
                if optimal_feats:
                    keep = [f for f in optimal_feats if f in X.columns]
                    if len(keep) >= 10:
                        X = X[keep]
            except Exception:
                pass

            y3 = _make_labels(df, 3).reindex(X.index).dropna()
            y5 = _make_labels(df, 5).reindex(X.index).dropna()

            idx = X.index.intersection(y3.index).intersection(y5.index)
            X  = X.loc[idx]
            y3 = y3.loc[idx].astype(int)
            y5 = y5.loc[idx].astype(int)

            if len(X) < 60:
                return {"success": False, "message": "有效样本不足 60 条"}

            self.feat_names = X.columns.tolist()
            self.classes_   = np.array(sorted(set(y3.values) | set(y5.values)))
            Xs = self.scaler.fit_transform(X.values)

            # ── 时序拆分：70% 训练 / 10% 验证（早停）/ 20% OOS 测试 ──
            n = len(Xs)
            split_train = int(n * 0.70)
            split_val   = int(n * 0.80)
            X_train = Xs[:split_train]
            X_val   = Xs[split_train:split_val]
            X_test  = Xs[split_val:]
            y3_train, y3_val, y3_test = y3.values[:split_train], y3.values[split_train:split_val], y3.values[split_val:]
            y5_train, y5_val, y5_test = y5.values[:split_train], y5.values[split_train:split_val], y5.values[split_val:]

            n_cls = len(self.classes_)

            # ── 训练三组模型（3日和5日各一套）────────────────────────
            self.lgb3 = _fit_with_early_stop(_build_lgb(n_cls), X_train, y3_train, X_val, y3_val)
            self.xgb3 = _fit_with_early_stop(_build_xgb(n_cls), X_train, y3_train, X_val, y3_val)
            self.lr3  = LogisticRegression(max_iter=600, class_weight="balanced",
                                           solver="lbfgs", random_state=42).fit(X_train, y3_train)

            self.lgb5 = _fit_with_early_stop(_build_lgb(n_cls), X_train, y5_train, X_val, y5_val)
            self.xgb5 = _fit_with_early_stop(_build_xgb(n_cls), X_train, y5_train, X_val, y5_val)
            self.lr5  = LogisticRegression(max_iter=600, class_weight="balanced",
                                           solver="lbfgs", random_state=42).fit(X_train, y5_train)

            # ── 1日二分类：明日涨超2%概率 ─────────────────────────
            y1d = _make_binary_label(df, 1, 0.02).reindex(X.index).dropna()
            idx1d = X.index.intersection(y1d.index)
            y1d = y1d.loc[idx1d].astype(int)
            Xs1d = self.scaler.transform(X.loc[idx1d].values)
            n1d = len(Xs1d)
            sp1d_train = int(n1d * 0.70)
            sp1d_val   = int(n1d * 0.80)
            X1d_train = Xs1d[:sp1d_train]
            X1d_val   = Xs1d[sp1d_train:sp1d_val]
            X1d_test  = Xs1d[sp1d_val:]
            y1d_train = y1d.values[:sp1d_train]
            y1d_val_a = y1d.values[sp1d_train:sp1d_val]
            y1d_test  = y1d.values[sp1d_val:]

            self.lgb1d = _fit_with_early_stop(_build_lgb(2), X1d_train, y1d_train, X1d_val, y1d_val_a)
            self.xgb1d = _fit_with_early_stop(_build_xgb(2), X1d_train, y1d_train, X1d_val, y1d_val_a)
            self.lr1d  = LogisticRegression(max_iter=600, class_weight="balanced",
                                            solver="lbfgs", random_state=42).fit(X1d_train, y1d_train)

            self.last_trained = datetime.now()

            # ── OOS 准确率评估 ────────────────────────────────────
            if len(X_test) >= 20:
                p3 = _ensemble_proba(
                    [(self.lgb3, self.WEIGHTS["lgb"]),
                     (self.xgb3, self.WEIGHTS["xgb"]),
                     (self.lr3,  self.WEIGHTS["lr"])],
                    X_test, self.classes_
                )
                p5 = _ensemble_proba(
                    [(self.lgb5, self.WEIGHTS["lgb"]),
                     (self.xgb5, self.WEIGHTS["xgb"]),
                     (self.lr5,  self.WEIGHTS["lr"])],
                    X_test, self.classes_
                )
                pred3 = self.classes_[np.argmax(p3, axis=1)] if p3 is not None else self.lgb3.predict(X_test)
                pred5 = self.classes_[np.argmax(p5, axis=1)] if p5 is not None else self.lgb5.predict(X_test)
                self.acc_1m = round(float(np.mean(pred3 == y3_test)) * 100, 1)
                self.acc_3m = round(float(np.mean(pred5 == y5_test)) * 100, 1)
                self.oos_samples = len(X_test)
            else:
                self.acc_1m = None
                self.acc_3m = None
                self.oos_samples = 0

            # OOS AUC for 1d binary model
            if len(X1d_test) >= 20:
                try:
                    from sklearn.metrics import roc_auc_score
                    p1d_lgb = self.lgb1d.predict_proba(X1d_test)[:, 1]
                    p1d_xgb = self.xgb1d.predict_proba(X1d_test)[:, 1]
                    p1d_lr  = self.lr1d.predict_proba(X1d_test)[:, 1]
                    p1d_ens = (p1d_lgb * self.WEIGHTS["lgb"] +
                               p1d_xgb * self.WEIGHTS["xgb"] +
                               p1d_lr  * self.WEIGHTS["lr"])
                    self.acc_1d = round(float(roc_auc_score(y1d_test, p1d_ens)), 4)
                except Exception:
                    self.acc_1d = None
            else:
                self.acc_1d = None

            # 3d/5d 用全量数据再 fit 提升预测质量
            # 1d 不做全量 refit，保留早停后状态以保证 OOS 评估无泄露
            self.lgb3.fit(Xs, y3.values)
            self.xgb3.fit(Xs, y3.values)
            self.lr3.fit(Xs, y3.values)
            self.lgb5.fit(Xs, y5.values)
            self.xgb5.fit(Xs, y5.values)
            self.lr5.fit(Xs, y5.values)

            self._save()
            return {
                "success":    True,
                "samples":    len(X),
                "train_rows": split_train,
                "test_rows":  len(X_test),
                "acc_1m":     self.acc_1m,
                "acc_3m":     self.acc_3m,
                "acc_1d":     self.acc_1d,
                "oos":        len(X_test) >= 20,
            }

        except Exception as e:
            logger.error(f"[{self.symbol}] 训练失败: {e}")
            return {"success": False, "message": str(e)}

    # ── 预测 ─────────────────────────────────────────────────────
    def predict(self, df: pd.DataFrame,
                global_data: dict = None,
                sector_flow_data: dict = None,
                macro_data: dict = None) -> dict:
        if not self._ready():
            loaded = self._load()
            if not loaded:
                result = self.train(df, global_data, sector_flow_data, macro_data)
                if not result.get("success"):
                    return self._empty()

        try:
            intraday_df = None
            try:
                from modules.data_fetcher import fetch_intraday_daily_features
                intraday_df = fetch_intraday_daily_features(self.symbol, days=10)
            except Exception:
                pass

            X = prepare_features(df.tail(80), global_data, sector_flow_data, macro_data, intraday_df)
            if X.empty:
                return self._empty()

            for c in self.feat_names:
                if c not in X.columns:
                    X[c] = 0.0
            X = X[self.feat_names].fillna(0)

            row = X.iloc[[-1]].values
            Xs  = self.scaler.transform(row)

            def _pred(lgb_m, xgb_m, lr_m):
                p = _ensemble_proba(
                    [(lgb_m, self.WEIGHTS["lgb"]),
                     (xgb_m, self.WEIGHTS["xgb"]),
                     (lr_m,  self.WEIGHTS["lr"])],
                    Xs, self.classes_
                )
                if p is None:
                    return {"prediction": "未知",
                            "probabilities": {"上涨": 33.3, "震荡": 33.4, "下跌": 33.3},
                            "confidence": "低"}
                proba_dict = {}
                for cls, prob in zip(self.classes_, p[0]):
                    proba_dict[self.LABEL_MAP.get(int(cls), str(cls))] = round(float(prob) * 100, 1)
                for lbl in ("上涨", "震荡", "下跌"):
                    proba_dict.setdefault(lbl, 0.0)
                main = max(proba_dict, key=proba_dict.get)
                conf = "高" if proba_dict[main] >= 60 else ("中" if proba_dict[main] >= 45 else "低")
                return {"prediction": main, "probabilities": proba_dict, "confidence": conf}

            r3 = _pred(self.lgb3, self.xgb3, self.lr3)
            r5 = _pred(self.lgb5, self.xgb5, self.lr5)

            # 1日二分类：明日涨超2%概率
            next_day_up_prob = None
            if self.lgb1d is not None and self.xgb1d is not None and self.lr1d is not None:
                try:
                    p1d_lgb = self.lgb1d.predict_proba(Xs)[0][1]
                    p1d_xgb = self.xgb1d.predict_proba(Xs)[0][1]
                    p1d_lr  = self.lr1d.predict_proba(Xs)[0][1]
                    p1d = (p1d_lgb * self.WEIGHTS["lgb"] +
                           p1d_xgb * self.WEIGHTS["xgb"] +
                           p1d_lr  * self.WEIGHTS["lr"])
                    next_day_up_prob = round(float(p1d) * 100, 1)
                except Exception:
                    pass

            # 特征重要性（LGB 为主，前10）
            try:
                imp = dict(zip(self.feat_names, self.lgb3.feature_importances_))
                top10 = dict(sorted(imp.items(), key=lambda x: x[1], reverse=True)[:10])
            except Exception:
                top10 = {}

            return {
                "3d":                 {**r3, "days": 3},
                "5d":                 {**r5, "days": 5},
                "next_day_up_prob":   next_day_up_prob,
                "feature_importance": {k: round(float(v), 4) for k, v in top10.items()},
                "acc_1m":             self.acc_1m,
                "acc_3m":             self.acc_3m,
                "acc_1d":             self.acc_1d,
                "last_trained":       self.last_trained.strftime("%Y-%m-%d %H:%M") if self.last_trained else "—",
                "disclaimer":         "⚠️ 量化预测不构成投资建议，仅供参考",
            }

        except Exception as e:
            logger.error(f"[{self.symbol}] 预测失败: {e}")
            return self._empty()

    # ── 内部辅助 ─────────────────────────────────────────────────
    def _ready(self):
        return all([self.lgb3, self.lgb5, self.xgb3, self.xgb5, self.lr3, self.lr5])

    def _empty(self):
        flat = {"上涨": 33.3, "震荡": 33.4, "下跌": 33.3}
        return {
            "3d":                 {"days": 3, "prediction": "未知", "probabilities": flat.copy(), "confidence": "低"},
            "5d":                 {"days": 5, "prediction": "未知", "probabilities": flat.copy(), "confidence": "低"},
            "next_day_up_prob":   None,
            "feature_importance": {},
            "acc_1m":             None,
            "acc_3m":             None,
            "acc_1d":             None,
            "last_trained":       "未训练",
            "disclaimer":         "⚠️ 量化预测不构成投资建议，仅供参考",
        }

    def _path(self):
        return os.path.join(MODEL_DIR, f"{self.symbol.replace('.','_')}.pkl")

    def _save(self):
        try:
            joblib.dump({
                "lgb3": self.lgb3, "lgb5": self.lgb5,
                "xgb3": self.xgb3, "xgb5": self.xgb5,
                "lr3":  self.lr3,  "lr5":  self.lr5,
                "lgb1d": self.lgb1d, "xgb1d": self.xgb1d, "lr1d": self.lr1d,
                "scaler":       self.scaler,
                "feat_names":   self.feat_names,
                "classes_":     self.classes_,
                "last_trained": self.last_trained,
                "acc_1m":       self.acc_1m,
                "acc_3m":       self.acc_3m,
                "acc_1d":       self.acc_1d,
                "oos_samples":  self.oos_samples,
            }, self._path())
        except Exception as e:
            logger.warning(f"保存模型失败: {e}")

    def _load(self) -> bool:
        p = self._path()
        if not os.path.exists(p):
            return False
        try:
            d = joblib.load(p)
            self.lgb3         = d["lgb3"]
            self.lgb5         = d["lgb5"]
            self.xgb3         = d["xgb3"]
            self.xgb5         = d["xgb5"]
            self.lr3          = d["lr3"]
            self.lr5          = d["lr5"]
            self.lgb1d        = d.get("lgb1d")
            self.xgb1d        = d.get("xgb1d")
            self.lr1d         = d.get("lr1d")
            self.scaler       = d["scaler"]
            self.feat_names   = d["feat_names"]
            self.classes_     = d.get("classes_", np.array([0, 1, 2]))
            self.last_trained = d["last_trained"]
            self.acc_1m       = d["acc_1m"]
            self.acc_3m       = d["acc_3m"]
            self.acc_1d       = d.get("acc_1d")
            self.oos_samples  = d.get("oos_samples", 0)
            if self.last_trained and (datetime.now() - self.last_trained).days > 7:
                logger.info(f"[{self.symbol}] 模型超7天未更新，建议重新训练")
            return True
        except Exception as e:
            logger.warning(f"加载模型失败: {e}")
            return False
