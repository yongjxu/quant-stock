# -*- coding: utf-8 -*-
"""
系统全局配置与动态阈值管理
所有模块从此处读取参数，不硬编码。
"""
import os
import json
import logging
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).parent.parent.parent
DATA_DIR   = BASE_DIR / "data" / "hedge_system"
DATA_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD_FILE  = DATA_DIR / "thresholds.json"
DECISION_FILE   = BASE_DIR / "decision_today.json"

# ── 按功能拆分的数据库文件 ─────────────────────────────────────────
DB_FILE         = DATA_DIR / "trades.db"      # 交易持仓（向后兼容别名）
DB_TRADES       = DATA_DIR / "trades.db"      # open_positions / closed_trades / paper_trades
DB_AGENTS       = DATA_DIR / "agents.db"      # agent_votes / agent_diagnostics
DB_ML           = DATA_DIR / "ml.db"          # training_samples / model_artifacts
DB_KNOWLEDGE    = DATA_DIR / "knowledge.db"   # lessons / blacklist
DB_SYSTEM       = DATA_DIR / "system.db"      # app_settings / evolution_log
DB_SECRETS      = DATA_DIR / "secrets.db"     # api_keys（独立隔离）


@dataclass
class SystemConfig:
    # ── 信号阈值（会被进化模块动态调整）────────────────────────────
    ab_z_entry:         float = 1.2     # AB价差入场Z阈值
    ab_z_exit:          float = 0.3     # AB价差平仓Z阈值
    strength_pct_entry: float = 3.0     # 强弱动量入场%
    strength_pct_exit:  float = 1.0     # 强弱动量平仓%
    momentum_window:    int   = 20      # 强弱动量计算窗口（日）
    zscore_window:      int   = 60      # Z-score滚动窗口（日）

    # ── 信号质量预过滤（ML模型阈值）─────────────────────────────────
    ml_min_score:       float = 0.55    # ML预测概率下限，低于此直接拒绝
    min_turnover_m:     float = 500.0   # 最低日均成交额（百万元），由进化模块动态调整

    # ── LLM投票 ──────────────────────────────────────────────────
    min_yes_votes:      int   = 4       # 最少赞成票数（5个代理中的N票）
    use_weighted_vote:  bool  = True    # 是否使用代理历史准确率加权

    # ── 仓位与风控 ────────────────────────────────────────────────
    capital:            float = 100000  # 总资金（元）
    max_pairs:          int   = 2       # 最多同时持仓对数
    max_risk_pct:       float = 0.03    # 单对最大风险（占总资金）
    max_leg_pct:        float = 0.15    # 单腿最大仓位（占总资金）
    max_hold_days:      int   = 3       # 最大持仓天数
    cool_days:          int   = 3       # 同对平仓后冷却天数

    # ── 交易成本（每对往返）─────────────────────────────────────────
    cost_rt:            float = 0.0046  # 佣金+印花+滑点

    # ── 进化目标 ──────────────────────────────────────────────────
    target_win_rate:    float = 0.65    # 目标胜率
    target_max_dd:      float = 0.08    # 目标最大回撤（绝对值上限）
    evolve_window:      int   = 20      # 复盘用最近N笔交易

    # ── LLM 服务商（持久化，避免每次重填）───────────────────────────
    llm_provider:       str   = "anthropic"   # anthropic | openai | rule

    # ── 系统元数据 ────────────────────────────────────────────────
    version:            str   = "2.0"
    last_evolved:       str   = ""
    evolution_count:    int   = 0

    def save(self):
        # 1. JSON 文件（CLI 工具兼容）
        THRESHOLD_FILE.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        # 2. 同步到 DB（app_settings 表）
        try:
            from modules.hedge_system.app_settings import set_settings, invalidate_cache
            set_settings({
                "capital":          str(self.capital),
                "llm_provider":     self.llm_provider,
                "ab_z_entry":       str(self.ab_z_entry),
                "ml_min_score":     str(self.ml_min_score),
                "min_turnover_m":   str(self.min_turnover_m),
                "min_yes_votes":    str(self.min_yes_votes),
                "max_hold_days":    str(self.max_hold_days),
                "use_weighted_vote": "true" if self.use_weighted_vote else "false",
                "max_risk_pct":     str(self.max_risk_pct),
                "max_leg_pct":      str(self.max_leg_pct),
                "cost_rt":          str(self.cost_rt),
                "evolution_count":  str(self.evolution_count),
            })
            invalidate_cache()
        except Exception as _e:
            logger.debug(f"[config] DB 同步失败: {_e}")

    @classmethod
    def load(cls) -> "SystemConfig":
        # 优先从 DB 加载
        try:
            from modules.hedge_system.app_settings import get_all_settings, _load_all
            _load_all()
            s = get_all_settings()
            if s.get("capital"):
                def _f(k, d):
                    try: return float(s[k]) if k in s else d
                    except: return d
                def _i(k, d):
                    try: return int(float(s[k])) if k in s else d
                    except: return d
                def _b(k, d):
                    v = s.get(k)
                    return (v.lower() in ("1","true","yes")) if v else d
                return cls(
                    capital            = _f("capital",           100000),
                    ab_z_entry         = _f("ab_z_entry",        1.2),
                    ml_min_score       = _f("ml_min_score",      0.55),
                    min_turnover_m     = _f("min_turnover_m",    500.0),
                    min_yes_votes      = _i("min_yes_votes",     4),
                    max_hold_days      = _i("max_hold_days",     3),
                    use_weighted_vote  = _b("use_weighted_vote", True),
                    max_risk_pct       = _f("max_risk_pct",      0.03),
                    max_leg_pct        = _f("max_leg_pct",       0.15),
                    cost_rt            = _f("cost_rt",           0.0046),
                    evolution_count    = _i("evolution_count",   0),
                    llm_provider       = s.get("llm_provider",   "anthropic"),
                )
        except Exception as _e:
            logger.debug(f"[config] DB 加载失败，回退 JSON: {_e}")

        # 回退：JSON 文件
        if THRESHOLD_FILE.exists():
            try:
                data = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))
                cfg = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
                cfg.save()   # 补写 DB
                return cfg
            except Exception as e:
                logger.warning(f"[config] JSON 加载失败，使用默认值: {e}")
        cfg = cls()
        cfg.save()
        return cfg

    def summary(self) -> str:
        return (
            f"AB入场Z≥{self.ab_z_entry} | 强弱入场≥{self.strength_pct_entry}% | "
            f"ML门槛≥{self.ml_min_score:.0%} | 最少{self.min_yes_votes}票 | "
            f"资金¥{self.capital:,.0f} | 进化{self.evolution_count}次"
        )


# 全局单例（懒加载）
_cfg: SystemConfig | None = None

def get_config() -> SystemConfig:
    global _cfg
    if _cfg is None:
        _cfg = SystemConfig.load()
    return _cfg

def invalidate_config_cache():
    """进化模块更新参数后调用，强制下次 get_config() 重新从 DB 读取"""
    global _cfg
    _cfg = None

def reload_config() -> SystemConfig:
    global _cfg
    _cfg = SystemConfig.load()
    return _cfg
