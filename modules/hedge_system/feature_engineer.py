# -*- coding: utf-8 -*-
"""
训练模块：特征工程 + ML 信号质量预测模型
- 从 Qlib/yfinance 历史数据生成特征矩阵
- 标签：回测后实际盈亏（1=盈利/0=亏损，含交易成本）
- 模型：LightGBM（可降级到 RandomForest）
- 每次进化后重新训练，更新模型文件
"""
import logging
import pickle
import sqlite3
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import json

import numpy as np
import pandas as pd

from modules.hedge_system.config import DB_ML, DATA_DIR, get_config
DB_FILE = DB_ML   # 向后兼容

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

MODEL_FILE = DATA_DIR / "signal_model.pkl"
FEATURE_DB = DB_ML

# ══════════════════════════════════════════════════════════════════
# 特征定义（与 Qlib 因子库对齐）
# ══════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    # AB/强弱信号特征
    "zscore",           # 当前偏离强度
    "zscore_abs",       # |zscore|
    "spread_pct",       # 价差偏离%
    "corr_20d",         # 20日相关性
    # 动量特征
    "stock_vol_20d",    # 个股20日年化波动率
    "index_vol_20d",    # 指数20日年化波动率
    "vol_ratio",        # 股票波动/指数波动
    # 流动性
    "turnover_m",       # 日均成交额（百万元）
    "liquidity_ok",     # 流动性是否达标
    # 市场环境（one-hot encoded）
    "regime_high_vol",
    "regime_trending",
    "regime_low_vol",
    "regime_oscillating",
    # 时间特征
    "day_of_week",      # 0=周一...4=周五
    "month",            # 1-12
    # 历史表现
    "recent_win_rate",  # 同标的最近20笔胜率（冷启动用全局先验）
    "agent_avg_acc",    # 代理平均准确率
]


def _encode_regime(regime: str) -> dict:
    return {
        "regime_high_vol":    int(regime == "high_vol"),
        "regime_trending":    int(regime == "trending"),
        "regime_low_vol":     int(regime == "low_vol"),
        "regime_oscillating": int(regime == "oscillating"),
    }


def signal_to_features(sig, regime: str, recent_wr: float = 0.55,
                        agent_acc: float = 0.60) -> dict:
    """将 ArbitrageSignal 转成特征字典"""
    az = abs(sig.zscore)
    feat = {
        "zscore":         sig.zscore,
        "zscore_abs":     az,
        "spread_pct":     abs(sig.spread_pct),
        "corr_20d":       sig.corr_20d,
        "stock_vol_20d":  sig.stock_vol,
        "index_vol_20d":  sig.index_vol,
        "vol_ratio":      sig.stock_vol / max(sig.index_vol, 0.001),
        "turnover_m":     sig.avg_turnover_m,
        "liquidity_ok":   int(sig.liquidity_ok),
        **_encode_regime(regime),
        "day_of_week":    datetime.now().weekday(),
        "month":          datetime.now().month,
        "recent_win_rate": recent_wr,
        "agent_avg_acc":   agent_acc,
    }
    return feat


# ══════════════════════════════════════════════════════════════════
# 训练数据存储与读取
# ══════════════════════════════════════════════════════════════════

def _get_conn():
    """ml.db — training_samples + model_artifacts"""
    conn = sqlite3.connect(str(FEATURE_DB))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS training_samples (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            date          TEXT,
            pair_name     TEXT,
            signal_type   TEXT,
            features_json TEXT,
            label         INTEGER,
            pnl_pct       REAL,
            exit_reason   TEXT,
            hold_days     INTEGER,
            created_at    TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_artifacts (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            trained_at      TEXT NOT NULL,
            model_type      TEXT,          -- 'lightgbm' | 'randomforest'
            n_samples       INTEGER,
            auc             REAL,
            pos_rate        REAL,
            feature_importance_json TEXT,  -- {feature: importance}
            hyperparams_json TEXT          -- key hyperparameters
        )
    """)
    conn.commit()
    return conn


def record_training_sample(date: str, pair_name: str, signal_type: str,
                             features: dict, label: int, pnl_pct: float,
                             exit_reason: str, hold_days: int):
    """记录一条训练样本（由复盘模块在交易结束后调用）"""
    try:
        conn = _get_conn()
        conn.execute(
            """INSERT INTO training_samples
               (date,pair_name,signal_type,features_json,label,pnl_pct,exit_reason,hold_days)
               VALUES(?,?,?,?,?,?,?,?)""",
            (date, pair_name, signal_type, json.dumps(features),
             label, pnl_pct, exit_reason, hold_days)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"[fe] record_training_sample: {e}")


def count_training_samples() -> int:
    """快速查询当前训练样本数"""
    try:
        conn = _get_conn()
        n = conn.execute("SELECT COUNT(*) FROM training_samples").fetchone()[0]
        conn.close()
        return n
    except Exception:
        return 0


def generate_synthetic_samples(n: int = 60) -> int:
    """
    冷启动兜底：基于 AB 套利策略的统计先验生成合成训练样本。
    不依赖网络/回测，仅用于让模型有最基础的先验方向。
    返回写入的样本数。
    """
    import random
    random.seed(42)
    rng = np.random.default_rng(42)

    written = 0
    regimes = ["high_vol", "trending", "low_vol", "oscillating"]
    today   = datetime.now().strftime("%Y-%m-%d")

    for i in range(n):
        regime  = regimes[i % len(regimes)]
        # 较高 Z + 低波动 + 高流动性 → 更可能盈利
        z       = rng.uniform(1.0, 2.8)
        vol_r   = rng.uniform(0.8, 3.0)
        liq     = int(rng.uniform(0, 1) > 0.2)
        corr    = rng.uniform(0.2, 0.9)
        wr      = rng.uniform(0.40, 0.75)
        acc     = rng.uniform(0.50, 0.75)

        # 简单先验规则决定 label：Z 适中 + 低波动 + 高流动性 = 更高盈利概率
        win_prob = (
            0.30
            + 0.15 * min((z - 1.0) / 1.5, 1.0)       # Z 贡献（1.0~2.5 正向）
            - 0.10 * max((z - 2.5) / 0.5, 0.0)        # 过高 Z 反而风险大
            + 0.10 * corr
            + 0.05 * liq
            - 0.05 * max(vol_r - 2.0, 0)              # 高波动扣分
            + 0.05 * (wr - 0.55)
            + (0.05 if regime == "oscillating" else -0.03 if regime == "trending" else 0)
        )
        label = int(rng.uniform(0, 1) < np.clip(win_prob, 0.25, 0.80))
        pnl   = rng.uniform(0.5, 4.0) if label else rng.uniform(-3.0, -0.2)

        feat = {
            "zscore":            z * (1 if i % 2 == 0 else -1),
            "zscore_abs":        z,
            "spread_pct":        z * rng.uniform(1.0, 2.0),
            "corr_20d":          corr,
            "stock_vol_20d":     rng.uniform(0.15, 0.45),
            "index_vol_20d":     rng.uniform(0.10, 0.25),
            "vol_ratio":         vol_r,
            "turnover_m":        rng.uniform(100, 2000),
            "liquidity_ok":      liq,
            "regime_high_vol":   int(regime == "high_vol"),
            "regime_trending":   int(regime == "trending"),
            "regime_low_vol":    int(regime == "low_vol"),
            "regime_oscillating":int(regime == "oscillating"),
            "day_of_week":       i % 5,
            "month":             (i % 12) + 1,
            "recent_win_rate":   wr,
            "agent_avg_acc":     acc,
        }
        record_training_sample(
            date=today, pair_name=f"synthetic_{i // 10}",
            signal_type="ab_spread", features=feat,
            label=label, pnl_pct=round(pnl, 4),
            exit_reason="take_profit" if label else "stop_loss",
            hold_days=int(rng.integers(1, 6)),
        )
        written += 1

    logger.info(f"[fe] 合成训练样本已生成：{written} 条")
    return written


def load_training_data(min_samples: int = 15) -> tuple[pd.DataFrame, pd.Series] | None:
    """加载全部训练样本，返回 (X, y)"""
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT features_json, label FROM training_samples ORDER BY date"
        ).fetchall()
        conn.close()
        if len(rows) < min_samples:
            logger.info(f"[fe] 训练样本不足 {len(rows)}/{min_samples}，需再积累 {min_samples - len(rows)} 条")
            return None
        X_rows, y_rows = [], []
        for r in rows:
            try:
                feat = json.loads(r["features_json"])
                X_rows.append({c: feat.get(c, 0.0) for c in FEATURE_COLS})
                y_rows.append(int(r["label"]))
            except Exception:
                continue
        X = pd.DataFrame(X_rows, columns=FEATURE_COLS).fillna(0)
        y = pd.Series(y_rows)
        return X, y
    except Exception as e:
        logger.warning(f"[fe] load_training_data: {e}")
        return None


# ══════════════════════════════════════════════════════════════════
# 模型训练与预测
# ══════════════════════════════════════════════════════════════════

def _build_model():
    """构建模型：优先 LightGBM，降级 RandomForest"""
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            num_leaves=15, min_child_samples=5,
            subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", random_state=42, verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import RandomForestClassifier
        logger.info("[fe] LightGBM 不可用，使用 RandomForest")
        return RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )


def train_model(force: bool = False) -> bool:
    """
    从数据库加载训练样本，训练信号质量分类器，保存模型。
    Returns: True 训练成功，False 样本不足或失败
    """
    data = load_training_data(min_samples=15)
    if data is None:
        return False

    X, y = data
    cfg  = get_config()

    if not force and MODEL_FILE.exists():
        # 检查是否需要重训（新增样本 > 10%）
        try:
            with open(MODEL_FILE, "rb") as f:
                saved = pickle.load(f)
            if saved.get("n_samples", 0) >= len(X) * 0.9:
                logger.info("[fe] 模型已是最新，跳过重训")
                return True
        except Exception:
            pass

    try:
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        model = _build_model()
        model.fit(X, y)

        # 交叉验证评估
        if len(X) >= 50:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
            auc = scores.mean()
        else:
            auc = 0.0

        trained_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        model_type = "lightgbm" if "lgb" in type(model).__module__ else "randomforest"

        # 特征重要性
        try:
            importances = dict(zip(FEATURE_COLS, model.feature_importances_.tolist()))
        except Exception:
            importances = {}

        # 关键超参
        try:
            params = {k: v for k, v in model.get_params().items()
                      if k in ("n_estimators", "max_depth", "learning_rate",
                               "num_leaves", "min_child_samples")}
        except Exception:
            params = {}

        payload = {
            "model":      model,
            "features":   FEATURE_COLS,
            "n_samples":  len(X),
            "auc":        round(auc, 4),
            "trained_at": trained_at,
            "pos_rate":   round(float(y.mean()), 3),
        }
        with open(MODEL_FILE, "wb") as f:
            pickle.dump(payload, f)

        # 持久化到数据库
        try:
            conn = _get_conn()
            conn.execute("""
                INSERT INTO model_artifacts
                (trained_at,model_type,n_samples,auc,pos_rate,
                 feature_importance_json,hyperparams_json)
                VALUES(?,?,?,?,?,?,?)""",
                (trained_at, model_type, len(X), round(auc, 4),
                 round(float(y.mean()), 3),
                 json.dumps(importances),
                 json.dumps(params))
            )
            conn.commit()
            conn.close()
        except Exception as _e:
            logger.debug(f"[fe] model_artifacts 写入失败: {_e}")

        logger.info(f"[fe] 模型训练完成：样本={len(X)} AUC={auc:.3f} 正例率={y.mean():.1%}")
        return True
    except Exception as e:
        logger.warning(f"[fe] 模型训练失败: {e}")
        return False


def predict_signal_quality(features: dict) -> float:
    """
    预测信号盈利概率。
    模型不存在或样本不足时返回先验概率 0.55（不拦截）。
    """
    if not MODEL_FILE.exists():
        return 0.55
    try:
        with open(MODEL_FILE, "rb") as f:
            payload = pickle.load(f)
        model = payload["model"]
        feat_cols = payload["features"]
        row = pd.DataFrame([[features.get(c, 0.0) for c in feat_cols]],
                            columns=feat_cols)
        prob = float(model.predict_proba(row)[0][1])
        return round(prob, 4)
    except Exception as e:
        logger.debug(f"[fe] predict 失败: {e}")
        return 0.55


def model_info() -> dict:
    if not MODEL_FILE.exists():
        return {"trained": False}
    try:
        with open(MODEL_FILE, "rb") as f:
            p = pickle.load(f)
        return {
            "trained":    True,
            "n_samples":  p.get("n_samples"),
            "auc":        float(p.get("auc") or 0),
            "trained_at": p.get("trained_at"),
            "pos_rate":   float(p.get("pos_rate") or 0),
        }
    except Exception:
        return {"trained": False}
