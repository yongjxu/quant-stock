# -*- coding: utf-8 -*-
"""
因子贡献度分析与最优特征选择模块

功能：
  1. 从所有已训练模型中聚合特征重要性（随机森林 feature_importances_）
  2. 按因子类别汇总贡献度
  3. 计算特征相关性矩阵（多重共线性检测）
  4. 逐步后向剔除法（TimeSeriesSplit CV）找到最优特征子集
  5. 宏观因子增量价值评估：技术面 vs. 技术+各宏观维度 的精度对比
  6. 生成最优特征配置并支持持久化
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

MODEL_DIR = "models"

# ══════════════════════════════════════════════════════════════════
# 因子分类定义
# ══════════════════════════════════════════════════════════════════

FACTOR_CATEGORIES: dict[str, list[str]] = {
    "价格动量":  ["ret_1d", "ret_3d", "ret_5d", "ret_10d"],
    "均线趋势":  ["dist_ma20", "dist_ma60", "dist_ma120",
                  "ma20_slope", "ma60_slope", "bull_align"],
    "MACD":      ["macd", "macd_hist", "macd_above_sig",
                  "macd_pos", "macd_hist_chg"],
    "RSI":       ["rsi6", "rsi14", "rsi_ob", "rsi_os"],
    "BOLL":      ["boll_pct_b", "boll_width"],
    "KDJ":       ["kdj_k", "kdj_j", "kdj_ob", "kdj_os"],
    "CCI":       ["cci", "cci_ob", "cci_os"],
    "成交量":    ["vol_ratio", "vol_ret_1d", "vol_ret_5d", "obv_slope"],
    "波动率":    ["vol5d", "vol10d", "hl_pct", "atr_pct"],
    "全球市场":  ["us_chg", "hk_chg", "jp_chg", "vix", "usd_chg"],
    "板块资金":  ["sector_net_flow", "sector_net_flow_pct",
                  "sector_avg_chg", "sector_rank_pct"],
    "政策因子":  ["policy_net", "policy_bull", "policy_bear"],
    "大宗商品":  ["commodity_avg_chg", "commodity_energy_chg",
                  "commodity_metal_chg", "commodity_agri_chg"],
}

CATEGORY_COLORS: dict[str, str] = {
    "价格动量":  "#FF6B6B",
    "均线趋势":  "#FFA07A",
    "MACD":      "#FFD700",
    "RSI":       "#90EE90",
    "BOLL":      "#87CEEB",
    "KDJ":       "#DDA0DD",
    "CCI":       "#B0C4DE",
    "成交量":    "#F0E68C",
    "波动率":    "#C0C0C0",
    "全球市场":  "#00CED1",
    "板块资金":  "#32CD32",
    "政策因子":  "#FF69B4",
    "大宗商品":  "#CD853F",
}

# 宏观因子大类（用于增量价值评估）
MACRO_GROUPS: dict[str, list[str]] = {
    "全球市场":  ["us_chg", "hk_chg", "jp_chg", "vix", "usd_chg"],
    "板块资金":  ["sector_net_flow", "sector_net_flow_pct",
                  "sector_avg_chg", "sector_rank_pct"],
    "政策因子":  ["policy_net", "policy_bull", "policy_bear"],
    "大宗商品":  ["commodity_avg_chg", "commodity_energy_chg",
                  "commodity_metal_chg", "commodity_agri_chg"],
}


def _feat_to_category(feat: str) -> str:
    for cat, feats in FACTOR_CATEGORIES.items():
        if feat in feats:
            return cat
    return "其他"


# ══════════════════════════════════════════════════════════════════
# 1. 跨模型重要性聚合
# ══════════════════════════════════════════════════════════════════

def aggregate_model_importance(model_dir: str = MODEL_DIR,
                                horizon: str = "3d") -> pd.DataFrame:
    """
    从所有已保存模型文件中提取特征重要性并聚合。

    horizon: '3d'（lgb3）或 '5d'（lgb5）

    返回 DataFrame: feature, category, mean_imp, std_imp, model_count, rank
    排序：mean_imp 降序
    """
    model_key = "lgb3" if horizon == "3d" else "lgb5"
    importance_accum: dict[str, list[float]] = {}

    pkl_files = [f for f in os.listdir(model_dir) if f.endswith(".pkl")]
    for fname in pkl_files:
        path = os.path.join(model_dir, fname)
        try:
            data = joblib.load(path)
            model = data.get(model_key)
            feat  = data.get("feat_names", [])
            if model is None or not feat:
                continue
            imps = model.feature_importances_
            if len(imps) != len(feat):
                continue
            for f, v in zip(feat, imps):
                importance_accum.setdefault(f, []).append(float(v))
        except Exception as e:
            logger.debug(f"读取模型 {fname} 失败: {e}")

    if not importance_accum:
        return pd.DataFrame()

    rows = []
    for feat, vals in importance_accum.items():
        rows.append({
            "feature":     feat,
            "category":    _feat_to_category(feat),
            "mean_imp":    round(np.mean(vals), 6),
            "std_imp":     round(np.std(vals), 6),
            "model_count": len(vals),
        })

    df = pd.DataFrame(rows).sort_values("mean_imp", ascending=False).reset_index(drop=True)
    df["rank"]    = df.index + 1
    df["cum_imp"] = df["mean_imp"].cumsum().round(4)
    # 归一化到百分比（各模型内已归一化，跨模型均值再归一化）
    total = df["mean_imp"].sum()
    df["imp_pct"] = (df["mean_imp"] / total * 100).round(2) if total > 0 else 0.0
    return df


# ══════════════════════════════════════════════════════════════════
# 2. 因子类别贡献度
# ══════════════════════════════════════════════════════════════════

def factor_category_contributions(imp_df: pd.DataFrame) -> pd.DataFrame:
    """
    将特征重要性按类别汇总。
    返回 DataFrame: category, total_imp_pct, feature_count, top_feature, color
    """
    if imp_df.empty:
        return pd.DataFrame()

    agg = (
        imp_df.groupby("category")
        .agg(
            total_imp = ("mean_imp", "sum"),
            feat_cnt  = ("feature",  "count"),
            top_feat  = ("feature",  "first"),   # 已按重要性降序排过
        )
        .reset_index()
    )
    total = agg["total_imp"].sum()
    agg["imp_pct"] = (agg["total_imp"] / total * 100).round(2) if total > 0 else 0.0
    agg["color"]   = agg["category"].map(CATEGORY_COLORS).fillna("#888888")
    return agg.sort_values("imp_pct", ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# 3. 特征相关性矩阵
# ══════════════════════════════════════════════════════════════════

def compute_feature_correlations(df: pd.DataFrame,
                                  macro_data: dict = None) -> pd.DataFrame:
    """
    对给定股票数据计算特征相关性矩阵（Pearson）。
    返回正方形 DataFrame，适合热力图展示。
    """
    from modules.ml_model import prepare_features
    X = prepare_features(df, macro_data=macro_data)
    if X.empty:
        return pd.DataFrame()
    return X.corr().round(3)


# ══════════════════════════════════════════════════════════════════
# 4. 宏观因子增量价值评估
# ══════════════════════════════════════════════════════════════════

def _cv_accuracy(X: np.ndarray, y: np.ndarray,
                  feat_mask: list[int], cv_splits: int = 5) -> float:
    """Walk-forward CV 准确率（LightGBM 快速评估）"""
    from sklearn.model_selection import TimeSeriesSplit
    import lightgbm as lgb

    if len(feat_mask) == 0:
        return 0.0

    tscv = TimeSeriesSplit(n_splits=cv_splits)
    scores = []
    for tr_idx, te_idx in tscv.split(X):
        if len(tr_idx) < 40 or len(te_idx) < 10:
            continue
        X_tr = X[np.ix_(tr_idx, feat_mask)]
        X_te = X[np.ix_(te_idx, feat_mask)]
        model = lgb.LGBMClassifier(
            n_estimators=100, max_depth=5, num_leaves=20,
            min_child_samples=10, random_state=42,
            class_weight="balanced", n_jobs=-1, verbose=-1,
        )
        model.fit(X_tr, y[tr_idx])
        scores.append(model.score(X_te, y[te_idx]))
    return round(float(np.mean(scores)) * 100, 2) if scores else 0.0


def assess_macro_factor_value(df: pd.DataFrame,
                               macro_data: dict = None,
                               horizon_days: int = 3,
                               threshold: float = 0.02,
                               cv_splits: int = 5) -> pd.DataFrame:
    """
    逐步添加宏观因子类别，评估每类对精度的增量贡献。

    实验组合：
      A. 纯技术（无宏观）
      B. A + 全球市场
      C. A + 板块资金
      D. A + 政策因子
      E. A + 大宗商品
      F. A + 全部宏观（全量）

    返回 DataFrame: combination, features_count, cv_accuracy_3d, delta_vs_tech
    """
    from modules.ml_model import prepare_features, _make_labels

    X_full = prepare_features(df, macro_data=macro_data or {})
    if X_full.empty or len(X_full) < 100:
        return pd.DataFrame()

    y = _make_labels(df, horizon_days, threshold).reindex(X_full.index).dropna()
    idx = X_full.index.intersection(y.index)
    X_all = X_full.loc[idx].fillna(0).values
    y_arr = y.loc[idx].values.astype(int)
    feat_names = X_full.columns.tolist()

    # 技术类特征索引
    macro_all_feats = {f for flist in MACRO_GROUPS.values() for f in flist}
    tech_idx = [i for i, f in enumerate(feat_names) if f not in macro_all_feats]

    rows = []
    baseline_acc = _cv_accuracy(X_all, y_arr, tech_idx, cv_splits)
    rows.append({
        "组合":       "A. 纯技术指标",
        "因子数量":   len(tech_idx),
        "CV准确率%":  baseline_acc,
        "增量贡献%":  0.0,
        "说明":       "均线/MACD/RSI/KDJ/CCI/成交量/波动率",
    })

    # 逐个宏观大类
    for group_name, group_feats in MACRO_GROUPS.items():
        add_idx = [i for i, f in enumerate(feat_names) if f in group_feats]
        combo_idx = sorted(set(tech_idx) | set(add_idx))
        acc = _cv_accuracy(X_all, y_arr, combo_idx, cv_splits)
        delta = round(acc - baseline_acc, 2)
        rows.append({
            "组合":       f"A + {group_name}",
            "因子数量":   len(combo_idx),
            "CV准确率%":  acc,
            "增量贡献%":  delta,
            "说明":       " / ".join(group_feats[:3]) + ("..." if len(group_feats) > 3 else ""),
        })

    # 全量
    all_idx = list(range(len(feat_names)))
    full_acc = _cv_accuracy(X_all, y_arr, all_idx, cv_splits)
    rows.append({
        "组合":       "F. 全量因子",
        "因子数量":   len(all_idx),
        "CV准确率%":  full_acc,
        "增量贡献%":  round(full_acc - baseline_acc, 2),
        "说明":       "技术 + 全球市场 + 板块资金 + 政策 + 商品",
    })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
# 5. 后向剔除 — 找最优特征子集
# ══════════════════════════════════════════════════════════════════

def run_backward_elimination(df: pd.DataFrame,
                              macro_data: dict = None,
                              horizon_days: int = 3,
                              threshold: float = 0.02,
                              cv_splits: int = 5,
                              tolerance: float = 0.005) -> dict:
    """
    基于 Walk-Forward CV 的后向特征剔除法。

    算法：
      1. 以所有特征建立基线 CV 准确率
      2. 训练 RF 获得初始重要性排序
      3. 从最不重要的特征开始，逐个尝试剔除
      4. 若剔除后 CV 准确率下降不超过 tolerance，则接受剔除
      5. 若 CV 准确率提升，则强制接受并更新 best_score
      6. 保留至少 10 个特征

    参数：
      tolerance: 允许的最大精度损失（如 0.005 = 0.5%）

    返回：
      {
        optimal_features: list[str],    # 最优特征集
        removed_features: list[str],    # 已删除特征
        baseline_acc: float,
        optimal_acc: float,
        improvement: float,
        elimination_path: list[dict],   # 每步的精度变化记录
        importance_df: pd.DataFrame,    # 全特征重要性
      }
    """
    from modules.ml_model import prepare_features, _make_labels

    X_full = prepare_features(df, macro_data=macro_data or {})
    if X_full.empty or len(X_full) < 100:
        return {}

    y = _make_labels(df, horizon_days, threshold).reindex(X_full.index).dropna()
    idx = X_full.index.intersection(y.index)
    if len(idx) < 80:
        return {}

    X = X_full.loc[idx].fillna(0).values
    y_arr = y.loc[idx].values.astype(int)
    feat_names = X_full.columns.tolist()
    n_feat = len(feat_names)

    # ── 基线准确率 ─────────────────────────────────────────────
    all_idx = list(range(n_feat))
    baseline_acc = _cv_accuracy(X, y_arr, all_idx, cv_splits)

    # ── 初始 LGB 重要性排序（升序，最不重要的先被考虑剔除）────
    import lightgbm as lgb
    lgb_init = lgb.LGBMClassifier(
        n_estimators=200, max_depth=6, num_leaves=31,
        min_child_samples=15, random_state=42,
        class_weight="balanced", n_jobs=-1, verbose=-1,
    )
    lgb_init.fit(X, y_arr)
    importances = lgb_init.feature_importances_.astype(float)
    importances = importances / importances.sum() if importances.sum() > 0 else importances

    # 构建重要性 DataFrame
    imp_df = pd.DataFrame({
        "feature":  feat_names,
        "category": [_feat_to_category(f) for f in feat_names],
        "raw_imp":  importances,
        "imp_pct":  (importances / importances.sum() * 100).round(3),
    }).sort_values("raw_imp", ascending=False).reset_index(drop=True)

    # 按重要性升序排列（待剔除候选顺序）
    sorted_by_imp_asc = np.argsort(importances).tolist()

    # ── 后向剔除 ────────────────────────────────────────────────
    current_idx = set(all_idx)
    removed: list[str] = []
    path: list[dict] = [{
        "步骤": 0,
        "操作": "基线（全特征）",
        "feature": "—",
        "CV准确率%": baseline_acc,
        "剩余特征数": n_feat,
    }]

    best_acc = baseline_acc

    for feat_i in sorted_by_imp_asc:
        if len(current_idx) <= 10:
            break
        fname = feat_names[feat_i]

        # 试验剔除
        trial_idx = sorted(current_idx - {feat_i})
        trial_acc = _cv_accuracy(X, y_arr, trial_idx, cv_splits)

        accept = trial_acc >= best_acc - tolerance

        path.append({
            "步骤":      len(removed) + 1,
            "操作":      "接受剔除" if accept else "保留",
            "feature":   fname,
            "CV准确率%": trial_acc,
            "剩余特征数": len(trial_idx),
        })

        if accept:
            current_idx = set(trial_idx)
            removed.append(fname)
            if trial_acc > best_acc:
                best_acc = trial_acc  # 剔除噪音特征反而提升了精度

    optimal_features = [feat_names[i] for i in sorted(current_idx)]
    optimal_acc = _cv_accuracy(X, y_arr, sorted(current_idx), cv_splits)

    return {
        "optimal_features":  optimal_features,
        "removed_features":  removed,
        "baseline_acc":      round(baseline_acc, 2),
        "optimal_acc":       round(optimal_acc, 2),
        "improvement":       round(optimal_acc - baseline_acc, 2),
        "n_original":        n_feat,
        "n_optimal":         len(optimal_features),
        "elimination_path":  path,
        "importance_df":     imp_df,
    }


# ══════════════════════════════════════════════════════════════════
# 6. 因子方差膨胀因子（VIF）—— 检测多重共线性
# ══════════════════════════════════════════════════════════════════

def compute_vif(df: pd.DataFrame, macro_data: dict = None,
                max_features: int = 30) -> pd.DataFrame:
    """
    计算各特征的方差膨胀因子（VIF）。
    VIF > 10 表示严重多重共线性，特征可能冗余。
    只取前 max_features 个最重要的特征计算（避免矩阵奇异）。
    """
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
    except ImportError:
        logger.warning("statsmodels 未安装，跳过 VIF 计算")
        return pd.DataFrame()

    from modules.ml_model import prepare_features
    X = prepare_features(df, macro_data=macro_data or {}).fillna(0)
    if X.empty or len(X) < 50:
        return pd.DataFrame()

    # 只取方差最大的 max_features 个（减少计算量）
    top_feats = X.var().nlargest(min(max_features, len(X.columns))).index.tolist()
    X_sub = X[top_feats].values

    rows = []
    for i, feat in enumerate(top_feats):
        try:
            vif_val = variance_inflation_factor(X_sub, i)
        except Exception:
            vif_val = np.nan
        rows.append({
            "feature":  feat,
            "category": _feat_to_category(feat),
            "VIF":      round(float(vif_val), 2) if np.isfinite(vif_val) else 999.0,
        })

    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# 7. 最优特征配置持久化
# ══════════════════════════════════════════════════════════════════

OPTIMAL_FEATURES_FILE = os.path.join("data", "optimal_features.json")


def save_optimal_features(features: list[str], meta: dict = None):
    """保存最优特征列表到 data/optimal_features.json"""
    import json
    os.makedirs("data", exist_ok=True)
    payload = {
        "features":   features,
        "n_features": len(features),
        "saved_at":   pd.Timestamp.now().isoformat(),
        **(meta or {}),
    }
    with open(OPTIMAL_FEATURES_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"最优特征配置已保存：{len(features)} 个特征")


def load_optimal_features() -> list[str]:
    """加载已保存的最优特征列表，若不存在则返回空列表"""
    import json
    if not os.path.exists(OPTIMAL_FEATURES_FILE):
        return []
    try:
        with open(OPTIMAL_FEATURES_FILE, "r", encoding="utf-8") as f:
            return json.load(f).get("features", [])
    except Exception:
        return []
