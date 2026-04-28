# -*- coding: utf-8 -*-
"""
宏观综合因子模块
整合：政策时间衰减分数 + 板块资金流向 + 海外市场 + 期货/大宗商品价格
供 ml_model.prepare_features() 调用
"""
import math
import logging
import numpy as np
from datetime import date
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── 板块 → 相关大宗商品 映射 ─────────────────────────────────────
SECTOR_COMMODITY_MAP: dict[str, list[str]] = {
    "石油能源":    ["WTI原油", "布伦特原油", "天然气"],
    "化工":        ["WTI原油", "天然气"],
    "钢铁":        ["螺纹钢", "铁矿石", "焦炭", "焦煤"],
    "有色金属":    ["铜", "铝", "黄金", "白银", "锌", "镍"],
    "黄金珠宝":    ["黄金", "白银"],
    "新能源电池":  ["铜", "镍", "锂"],
    "光伏风电":    ["铜", "铝"],
    "半导体芯片":  ["铜"],
    "农林牧渔":    ["大豆", "玉米", "棉花"],
    "食品饮料":    ["大豆", "白糖", "玉米", "豆油"],
    "纺织服装":    ["棉花"],
    "汽车整车":    ["铜", "铝"],
    "汽车零部件":  ["铜", "铝", "橡胶"],
    "建筑建材":    ["螺纹钢", "铝"],
    "交通运输":    ["WTI原油", "布伦特原油"],
    "电力公用":    ["天然气", "焦煤"],
    "医药生物":    ["WTI原油"],   # API原料油
    "保险证券":    ["黄金"],      # 避险资产联动
}

# 商品分类（用于分项因子）
_ENERGY  = {"WTI原油", "布伦特原油", "天然气", "燃料油", "原油"}
_METAL   = {"黄金", "白银", "铜", "铝", "锌", "镍", "锡", "铁矿石", "螺纹钢", "热卷", "铅"}
_AGRI    = {"大豆", "玉米", "棉花", "白糖", "小麦", "豆粕", "豆油", "苹果", "橡胶", "菜油"}

# 政策半衰期（天）：衡量一项政策效力随时间衰减的速度
POLICY_HALF_LIFE: dict[str, int] = {
    "两会":    365,    # 年度方向性政策，效力持续1年
    "产业政策": 270,    # 中期产业规划
    "货币财政": 180,    # 货币政策传导周期约半年
    "国际形势": 90,     # 国际局势变化快
}
DEFAULT_HALF_LIFE = 180


# ══════════════════════════════════════════════════════════════════
# 政策时间衰减因子
# ══════════════════════════════════════════════════════════════════

def policy_time_decay(policy_date: date, category: str = "") -> float:
    """
    指数时间衰减权重。
    policy_date 当天 → 1.0；经过 half_life 天 → 0.5；经过 2×half_life 天 → 0.25
    """
    half_life = POLICY_HALF_LIFE.get(category, DEFAULT_HALF_LIFE)
    days = max(0, (date.today() - policy_date).days)
    return math.exp(-days * math.log(2) / half_life)


def get_policy_factor(symbol: str, sector: str = None) -> dict:
    """
    计算个股+所属板块的时间衰减政策因子。

    权重逻辑：
      - 个股直接被政策点名：intensity × decay × 1.5
      - 板块间接受益政策：intensity × decay × 1.0
      - 利好 → 正向贡献，利空 → 负向贡献

    返回 {policy_net, policy_bull, policy_bear}
    """
    try:
        from modules.policy_analyzer import POLICY_DB, get_policy_for_stock
    except Exception:
        return {"policy_net": 0.0, "policy_bull": 0.0, "policy_bear": 0.0}

    processed_ids: set[str] = set()
    net = bull = bear = 0.0

    # ── 个股直接关联政策（权重 1.5x）────────────────────────────
    for item in get_policy_for_stock(symbol):
        p = item["policy"]
        if p["id"] in processed_ids:
            continue
        processed_ids.add(p["id"])
        decay = policy_time_decay(p["date"], p.get("category", ""))
        w = p["intensity"] * decay * 1.5
        if p["direction"] == "利好":
            bull += w
            net  += w
        else:
            bear += w
            net  -= w

    # ── 板块关联政策（权重 1.0x）────────────────────────────────
    if sector:
        for p in POLICY_DB:
            if p["id"] in processed_ids:
                continue
            p_sectors_str = " ".join(p.get("sectors", []))
            # 宽松匹配：板块名出现在政策sectors中，或政策sector关键词出现在板块名中
            if sector in p_sectors_str or any(s in sector for s in p.get("sectors", [])):
                processed_ids.add(p["id"])
                decay = policy_time_decay(p["date"], p.get("category", ""))
                w = p["intensity"] * decay
                if p["direction"] == "利好":
                    bull += w
                    net  += w
                else:
                    bear += w
                    net  -= w

    return {
        "policy_net":  round(net,  3),
        "policy_bull": round(bull, 3),
        "policy_bear": round(bear, 3),
    }


# ══════════════════════════════════════════════════════════════════
# 大宗商品/期货因子
# ══════════════════════════════════════════════════════════════════

def get_commodity_factor(
    sector: str,
    intl_df: Optional[pd.DataFrame] = None,
    dom_df:  Optional[pd.DataFrame] = None,
) -> dict:
    """
    计算板块相关大宗商品的价格涨跌因子。
    正值 = 原材料涨价（上游产品价格上升 / 下游成本压力增加）。
    返回 {commodity_avg_chg, commodity_energy_chg, commodity_metal_chg, commodity_agri_chg}
    """
    relevant = SECTOR_COMMODITY_MAP.get(sector or "", [])
    empty = {
        "commodity_avg_chg":    0.0,
        "commodity_energy_chg": 0.0,
        "commodity_metal_chg":  0.0,
        "commodity_agri_chg":   0.0,
    }
    if not relevant:
        return empty

    chg_vals: list[float] = []
    energy_chgs: list[float] = []
    metal_chgs:  list[float] = []
    agri_chgs:   list[float] = []
    fetched: set[str] = set()

    def _try_add(df: Optional[pd.DataFrame], name_col: str = "name", chg_col: str = "change_pct"):
        if df is None or df.empty:
            return
        for name in relevant:
            if name in fetched:
                continue
            rows = df[df[name_col].astype(str) == name]
            if rows.empty:
                continue
            chg = float(rows.iloc[0][chg_col])
            if not np.isfinite(chg):
                continue
            chg_vals.append(chg)
            fetched.add(name)
            if name in _ENERGY:
                energy_chgs.append(chg)
            if name in _METAL:
                metal_chgs.append(chg)
            if name in _AGRI:
                agri_chgs.append(chg)

    _try_add(intl_df)                        # 国际行情（yfinance）
    _try_add(dom_df, name_col="name")        # 国内期货（akshare）

    return {
        "commodity_avg_chg":    round(float(np.mean(chg_vals))    if chg_vals    else 0.0, 3),
        "commodity_energy_chg": round(float(np.mean(energy_chgs)) if energy_chgs else 0.0, 3),
        "commodity_metal_chg":  round(float(np.mean(metal_chgs))  if metal_chgs  else 0.0, 3),
        "commodity_agri_chg":   round(float(np.mean(agri_chgs))   if agri_chgs   else 0.0, 3),
    }


# ══════════════════════════════════════════════════════════════════
# 全量宏观因子聚合
# ══════════════════════════════════════════════════════════════════

def build_macro_features(
    symbol: str,
    sector: str = None,
    global_data: dict = None,
    sector_flow_data: dict = None,
    intl_df: Optional[pd.DataFrame] = None,
    dom_df:  Optional[pd.DataFrame] = None,
) -> dict:
    """
    构建完整宏观因子字典，供 prepare_features(macro_data=...) 使用。

    参数：
      symbol          — 股票代码（用于查找政策关联）
      sector          — 所属板块名（用于查找商品/政策关联）
      global_data     — session_state["global_data"]，含海外指数行情
      sector_flow_data— {net_flow, net_flow_pct, avg_chg, rank_pct}
      intl_df         — fetch_intl_commodities() 结果
      dom_df          — fetch_domestic_realtime() 结果
    """
    result: dict = {}

    # ── 政策因子 ─────────────────────────────────────────────────
    result.update(get_policy_factor(symbol, sector))

    # ── 大宗商品因子 ─────────────────────────────────────────────
    result.update(get_commodity_factor(sector or "", intl_df, dom_df))

    # ── 全球市场因子 ─────────────────────────────────────────────
    gd = global_data or {}
    us_vals = [
        gd[n]["change_pct"]
        for n in ("标普500", "纳斯达克")
        if n in gd and gd[n].get("change_pct") is not None
    ]
    result["us_chg"]  = round(float(np.mean(us_vals)) if us_vals else 0.0, 3)
    result["hk_chg"]  = round(float(gd.get("恒生指数", {}).get("change_pct") or 0.0), 3)
    result["jp_chg"]  = round(float(gd.get("日经225",  {}).get("change_pct") or 0.0), 3)

    # VIX：优先从 intl_df 取（价格值），缺省 20
    vix_val = 20.0
    if intl_df is not None and not intl_df.empty:
        vix_rows = intl_df[intl_df["name"] == "VIX恐慌"]
        if not vix_rows.empty:
            vix_val = float(vix_rows.iloc[0].get("price", 20.0) or 20.0)
    result["vix"] = round(vix_val, 2)

    # 美元指数变化（UUP ETF）
    usd_chg = 0.0
    if intl_df is not None and not intl_df.empty:
        usd_rows = intl_df[intl_df["name"] == "美元指数"]
        if not usd_rows.empty:
            usd_chg = float(usd_rows.iloc[0].get("change_pct", 0.0) or 0.0)
    result["usd_chg"] = round(usd_chg, 3)

    # ── 板块资金流向因子 ─────────────────────────────────────────
    sf = sector_flow_data or {}
    result["sector_net_flow"]     = float(sf.get("net_flow",     0.0) or 0.0)
    result["sector_net_flow_pct"] = float(sf.get("net_flow_pct", 0.0) or 0.0)
    result["sector_avg_chg"]      = float(sf.get("avg_chg",      0.0) or 0.0)
    result["sector_rank_pct"]     = float(sf.get("rank_pct",     0.5) or 0.5)

    return result
