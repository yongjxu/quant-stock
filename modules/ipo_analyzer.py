# -*- coding: utf-8 -*-
"""
新股分析模块 — 即将上市新股机会评估

数据源：
  - akshare stock_new_ipo_cninfo      — 新股申购/上市日历（巨潮资讯）
  - akshare stock_individual_info_em  — 个股行业信息（东财）
  - akshare stock_ipo_declare_em      — IPO申报企业（含拟上市板块）

分析维度：
  1. 板块热度    — 实时行业资金净流入排名
  2. 政策支持    — 时间衰减政策评分
  3. 市场环境    — VIX + 美股/港股环境
  4. 估值吸引力  — 发行PE vs 行业PE
  5. 上市板块    — 科创板/创业板首5日无涨跌幅限制溢价
"""

import logging
import math
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# 常量配置
# ══════════════════════════════════════════════════════════════════

# 板块代码识别（股票代码前缀 → 交易所/板块）
def detect_board(code: str) -> str:
    code = str(code).strip()
    if code.startswith("688"):
        return "科创板"
    if code.startswith("301") or code.startswith("300"):
        return "创业板"
    if code.startswith("920") or code.startswith("83") or code.startswith("87"):
        return "北交所"
    if code.startswith("60") or code.startswith("601") or code.startswith("603") or code.startswith("605"):
        return "沪市主板"
    if code.startswith("00") or code.startswith("001") or code.startswith("002") or code.startswith("003"):
        return "深市主板"
    return "主板"


# 各板块上市首日规则
BOARD_RULES = {
    "科创板":   {"first_days_free": 5,  "daily_limit": 0.20, "pop_bonus": 15},
    "创业板":   {"first_days_free": 5,  "daily_limit": 0.20, "pop_bonus": 12},
    "北交所":   {"first_days_free": 5,  "daily_limit": 0.30, "pop_bonus": 10},
    "沪市主板": {"first_days_free": 5,  "daily_limit": 0.10, "pop_bonus": 8},
    "深市主板": {"first_days_free": 5,  "daily_limit": 0.10, "pop_bonus": 8},
    "主板":     {"first_days_free": 5,  "daily_limit": 0.10, "pop_bonus": 8},
}

# 行业关键词 → 我们的自定义板块（用于从 akshare 行业名称映射）
INDUSTRY_SECTOR_MAP = {
    # 科技
    "半导体":    "半导体芯片",
    "集成电路":  "半导体芯片",
    "芯片":      "半导体芯片",
    "光刻":      "半导体芯片",
    "人工智能":  "人工智能",
    "AI":        "人工智能",
    "大数据":    "计算机软件",
    "云计算":    "计算机软件",
    "软件":      "计算机软件",
    "信息技术":  "计算机软件",
    "通信":      "通信",
    "5G":        "通信",
    "消费电子":  "消费电子",
    "电子":      "消费电子",
    "面板":      "消费电子",
    # 新能源
    "光伏":      "光伏风电",
    "风电":      "光伏风电",
    "储能":      "新能源电池",
    "锂电":      "新能源电池",
    "锂离子":    "新能源电池",
    "动力电池":  "新能源电池",
    "新能源汽车": "汽车整车",
    "汽车零部件": "汽车零部件",
    "汽车":      "汽车整车",
    # 医药
    "医药":      "医药生物",
    "生物制品":  "医药生物",
    "医疗器械":  "医疗器械",
    "体外诊断":  "医疗器械",
    "CXO":       "医药生物",
    # 材料
    "化工":      "化工",
    "新材料":    "有色金属",
    "碳纤维":    "化工",
    "铜":        "有色金属",
    "铝":        "有色金属",
    "锂":        "有色金属",
    "稀土":      "有色金属",
    "黄金":      "黄金珠宝",
    "钢铁":      "钢铁",
    # 金融
    "银行":      "银行",
    "保险":      "保险证券",
    "证券":      "保险证券",
    "基金":      "保险证券",
    # 消费
    "食品":      "食品饮料",
    "白酒":      "食品饮料",
    "饮料":      "食品饮料",
    "调味":      "食品饮料",
    "餐饮":      "食品饮料",
    "家电":      "家用电器",
    "家用电器":  "家用电器",
    "纺织":      "纺织服装",
    "服装":      "纺织服装",
    # 工业
    "机械":      "机械设备",
    "自动化":    "工业自动化",
    "机器人":    "工业自动化",
    "仪器":      "机械设备",
    # 能源
    "石油":      "石油能源",
    "煤炭":      "石油能源",
    "天然气":    "石油能源",
    "电力":      "电力公用",
    # 军工
    "军工":      "军工",
    "国防":      "军工",
    "航空":      "军工",
    "航天":      "军工",
    "船舶":      "军工",
    # 其他
    "农业":      "农林牧渔",
    "养殖":      "农林牧渔",
    "建筑":      "建筑建材",
    "建材":      "建筑建材",
    "房地产":    "房地产",
    "物流":      "交通运输",
    "航运":      "交通运输",
    "传媒":      "传媒游戏",
    "游戏":      "传媒游戏",
    "教育":      "教育",
}

# 板块参考PE（用于估值评估，数据为近似市场中位数）
SECTOR_REFERENCE_PE = {
    "半导体芯片":  45,
    "人工智能":    60,
    "计算机软件":  35,
    "光伏风电":    20,
    "新能源电池":  25,
    "汽车整车":    18,
    "医药生物":    30,
    "医疗器械":    35,
    "化工":        20,
    "有色金属":    18,
    "银行":        6,
    "保险证券":    12,
    "食品饮料":    30,
    "家用电器":    18,
    "消费电子":    25,
    "工业自动化":  30,
    "机械设备":    22,
    "军工":        40,
    "通信":        25,
    "交通运输":    15,
    "建筑建材":    12,
    "钢铁":        10,
    "石油能源":    12,
    "电力公用":    18,
    "农林牧渔":    20,
}

DEFAULT_SECTOR_PE = 25  # 未知行业使用


# ══════════════════════════════════════════════════════════════════
# 数据获取
# ══════════════════════════════════════════════════════════════════

def fetch_upcoming_ipos(days_ahead: int = 30) -> pd.DataFrame:
    """
    获取即将申购/上市的新股列表（最近 days_ahead 天内）。
    数据源：akshare stock_new_ipo_cninfo（巨潮资讯）
    返回标准化 DataFrame。
    """
    try:
        import akshare as ak
        raw = ak.stock_new_ipo_cninfo()
    except Exception as e:
        logger.warning(f"fetch_upcoming_ipos: {e}")
        return pd.DataFrame()

    if raw.empty:
        return pd.DataFrame()

    raw = raw.rename(columns={
        "证劵代码":     "code",
        "证券简称":     "name",
        "上市日期":     "list_date",
        "申购日期":     "apply_date",
        "发行价":       "issue_price",
        "总发行数量":   "total_shares",
        "发行市盈率":   "issue_pe",
        "上网发行中签率": "win_rate",
        "摇号结果公告日": "lottery_date",
        "中签公告日":   "result_date",
        "中签缴款日":   "payment_date",
        "网上申购上限":  "apply_limit",
        "上网发行数量":  "online_shares",
    })

    # 解析日期
    for col in ["apply_date", "list_date", "lottery_date", "payment_date"]:
        if col in raw.columns:
            raw[col] = pd.to_datetime(raw[col], errors="coerce")

    today      = pd.Timestamp.today().normalize()
    cutoff     = today + pd.Timedelta(days=days_ahead)
    past_limit = today - pd.Timedelta(days=30)   # 也显示近30天已上市的

    # 分两类：即将申购 / 近期已上市
    mask_upcoming = (
        raw["apply_date"].notna() &
        (raw["apply_date"] >= today) &
        (raw["apply_date"] <= cutoff)
    )
    mask_listed = (
        raw["list_date"].notna() &
        (raw["list_date"] >= past_limit) &
        (raw["list_date"] <= today)
    )
    mask_pending = (
        raw["list_date"].isna() &
        raw["apply_date"].notna() &
        (raw["apply_date"] >= past_limit)
    )

    combined = raw[mask_upcoming | mask_listed | mask_pending].copy()
    if combined.empty:
        combined = raw.head(30).copy()

    combined["board"]    = combined["code"].apply(lambda x: detect_board(str(x)))
    combined["status"]   = "未知"
    combined.loc[combined["list_date"].notna() & (combined["list_date"] <= today), "status"] = "已上市"
    combined.loc[combined["list_date"].isna() & combined["apply_date"].notna() &
                 (combined["apply_date"] >= today), "status"] = "即将申购"
    combined.loc[combined["list_date"].isna() & combined["apply_date"].notna() &
                 (combined["apply_date"] < today) & combined["list_date"].isna(), "status"] = "待上市"

    return combined.reset_index(drop=True)


def fetch_ipo_industry(code: str) -> str:
    """查询单只新股的行业分类（东财接口）"""
    try:
        import akshare as ak
        info = ak.stock_individual_info_em(symbol=str(code).zfill(6))
        industry_row = info[info["item"] == "行业"]
        if not industry_row.empty:
            return str(industry_row["value"].iloc[0])
    except Exception as e:
        logger.debug(f"fetch_ipo_industry({code}): {e}")
    return ""


def batch_fetch_industries(codes: list, max_workers: int = 5) -> dict:
    """批量获取行业（并发）"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    result = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(fetch_ipo_industry, c): c for c in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                result[code] = fut.result()
            except Exception:
                result[code] = ""
    return result


# ══════════════════════════════════════════════════════════════════
# 行业 → 板块 映射
# ══════════════════════════════════════════════════════════════════

def map_industry_to_sector(industry: str) -> str:
    """将东财行业分类映射到我们的33个自定义板块"""
    if not industry:
        return "其他"
    for kw, sector in INDUSTRY_SECTOR_MAP.items():
        if kw in industry:
            return sector
    return "其他"


# ══════════════════════════════════════════════════════════════════
# 各维度评分
# ══════════════════════════════════════════════════════════════════

def _score_sector_heat(sector: str, flow_df: Optional[pd.DataFrame]) -> tuple[float, str]:
    """
    板块热度分（满分30）
    数据来源：实时行业资金流向排名
    """
    if flow_df is None or flow_df.empty or sector in ("其他", ""):
        return 15.0, "数据不足，使用中性分"

    try:
        from modules.sector_flow import EM_SECTOR_MAP
        em_keywords = EM_SECTOR_MAP.get(sector, [])
        if not em_keywords:
            return 15.0, f"板块[{sector}]无资金流向映射"

        matched = flow_df[flow_df["行业"].apply(
            lambda x: any(kw in str(x) for kw in em_keywords)
        )]
        if matched.empty:
            return 15.0, "行业资金数据未匹配"

        row       = matched.iloc[0]
        n         = len(flow_df)
        rank_idx  = flow_df.index[flow_df["行业"] == row["行业"]][0]
        rank_pct  = 1.0 - rank_idx / max(n - 1, 1)   # 1=最热，0=最冷
        net_flow  = float(row.get("净流入亿", 0) or 0)
        avg_chg   = float(row.get("涨跌幅%", 0) or 0)

        score = round(rank_pct * 30, 1)
        detail = (f"净流入 {net_flow:+.1f}亿 | 涨跌 {avg_chg:+.2f}% | "
                  f"行业排名 {rank_idx+1}/{n}（前{(1-rank_pct)*100:.0f}%）")
        return score, detail
    except Exception as e:
        logger.debug(f"_score_sector_heat: {e}")
        return 15.0, "评分异常"


def _score_policy(sector: str, symbol_name: str = "") -> tuple[float, str]:
    """
    政策支持分（满分25）
    基于时间衰减政策评分（正→利好，负→利空）
    """
    try:
        from modules.macro_features import get_policy_factor
        pf = get_policy_factor("", sector)   # 只看板块级别
        net = pf.get("policy_net", 0.0)
        bull = pf.get("policy_bull", 0.0)
        bear = pf.get("policy_bear", 0.0)

        # 将 net_score 映射到 0-25 分（net 典型范围 -10 到 +15）
        score = round(max(0.0, min(25.0, 12.5 + net * 1.5)), 1)
        if net > 3:
            detail = f"政策强力支持（净分 +{net:.1f}，利好 {bull:.1f}）"
        elif net > 1:
            detail = f"政策适度利好（净分 +{net:.1f}）"
        elif net > -1:
            detail = f"政策中性（净分 {net:.1f}）"
        elif net > -3:
            detail = f"存在政策压制（净分 {net:.1f}，利空 {bear:.1f}）"
        else:
            detail = f"政策明显利空（净分 {net:.1f}，利空 {bear:.1f}）"
        return score, detail
    except Exception as e:
        logger.debug(f"_score_policy: {e}")
        return 12.5, "政策评分异常"


def _score_market_env(intl_df: Optional[pd.DataFrame],
                       global_data: Optional[dict]) -> tuple[float, str]:
    """
    市场环境分（满分20）
    VIX + 美股 + 港股综合评分
    """
    score = 10.0
    details = []

    vix = 20.0
    us_chg = 0.0
    hk_chg = 0.0

    if intl_df is not None and not intl_df.empty:
        vix_row = intl_df[intl_df["name"] == "VIX恐慌"]
        if not vix_row.empty:
            vix = float(vix_row.iloc[0].get("price", 20) or 20)

    gd = global_data or {}
    us_vals = [gd[n]["change_pct"] for n in ("标普500", "纳斯达克")
               if n in gd and gd[n].get("change_pct") is not None]
    us_chg = float(np.mean(us_vals)) if us_vals else 0.0
    hk_chg = float(gd.get("恒生指数", {}).get("change_pct") or 0.0)

    # VIX评分（0-8）
    if vix < 15:
        vix_s = 8; details.append(f"VIX {vix:.0f}（极低恐慌）")
    elif vix < 20:
        vix_s = 6; details.append(f"VIX {vix:.0f}（低恐慌）")
    elif vix < 25:
        vix_s = 4; details.append(f"VIX {vix:.0f}（中性）")
    elif vix < 30:
        vix_s = 2; details.append(f"VIX {vix:.0f}（偏高）")
    else:
        vix_s = 0; details.append(f"VIX {vix:.0f}（高恐慌❗）")

    # 美股评分（0-6）
    if us_chg > 0.5:
        us_s = 6; details.append(f"美股 +{us_chg:.1f}%↑")
    elif us_chg > 0:
        us_s = 4; details.append(f"美股 +{us_chg:.1f}%")
    elif us_chg > -0.5:
        us_s = 2; details.append(f"美股 {us_chg:.1f}%")
    else:
        us_s = 0; details.append(f"美股 {us_chg:.1f}%↓")

    # 港股评分（0-6）
    if hk_chg > 0.5:
        hk_s = 6; details.append(f"港股 +{hk_chg:.1f}%↑")
    elif hk_chg > 0:
        hk_s = 4; details.append(f"港股 +{hk_chg:.1f}%")
    elif hk_chg > -0.5:
        hk_s = 2; details.append(f"港股 {hk_chg:.1f}%")
    else:
        hk_s = 0; details.append(f"港股 {hk_chg:.1f}%↓")

    score = float(vix_s + us_s + hk_s)
    return score, " | ".join(details) if details else "市场数据不足"


def _score_valuation(issue_pe: Optional[float], sector: str) -> tuple[float, str]:
    """
    估值吸引力分（满分25）
    发行PE vs 行业参考PE
    """
    if issue_pe is None or np.isnan(float(issue_pe if issue_pe else float("nan"))):
        return 12.5, "发行PE未知，使用中性分"

    try:
        issue_pe_f = float(issue_pe)
    except Exception:
        return 12.5, "发行PE数据异常"

    ref_pe = SECTOR_REFERENCE_PE.get(sector, DEFAULT_SECTOR_PE)
    ratio  = issue_pe_f / ref_pe

    if ratio <= 0.6:
        score = 25.0; desc = f"极具吸引力（发行PE {issue_pe_f:.1f}，行业参考 {ref_pe}，折价 {(1-ratio)*100:.0f}%）"
    elif ratio <= 0.8:
        score = 21.0; desc = f"估值偏低（折价 {(1-ratio)*100:.0f}%）"
    elif ratio <= 1.0:
        score = 17.0; desc = f"估值合理（相当于行业 {ratio*100:.0f}%）"
    elif ratio <= 1.2:
        score = 12.0; desc = f"估值略贵（溢价 {(ratio-1)*100:.0f}%）"
    elif ratio <= 1.5:
        score = 7.0;  desc = f"估值偏贵（溢价 {(ratio-1)*100:.0f}%）"
    else:
        score = 3.0;  desc = f"估值昂贵（溢价 {(ratio-1)*100:.0f}%，需谨慎）"

    return round(score, 1), f"发行PE {issue_pe_f:.1f}x | 行业参考PE {ref_pe}x | {desc}"


def _board_bonus(board: str) -> tuple[float, str]:
    """板块上市规则奖励分（满分0-15，科创板最高）"""
    rule   = BOARD_RULES.get(board, BOARD_RULES["主板"])
    bonus  = float(rule.get("pop_bonus", 8))
    detail = (f"首5日无涨跌幅 | 日限 ±{rule['daily_limit']*100:.0f}% | "
              f"首日弹性奖励 +{bonus:.0f}分")
    return bonus, detail


# ══════════════════════════════════════════════════════════════════
# 综合评分与建议
# ══════════════════════════════════════════════════════════════════

def score_ipo(row: pd.Series,
              industry: str = "",
              flow_df: Optional[pd.DataFrame] = None,
              intl_df: Optional[pd.DataFrame] = None,
              global_data: Optional[dict] = None) -> dict:
    """
    对单只新股进行综合评分分析。

    满分结构（总分100+15板块奖励）：
      板块热度   30分
      政策支持   25分
      市场环境   20分
      估值吸引力 25分
      板块奖励   0-15分（科创/创业板首5日弹性）

    返回详细评分字典。
    """
    code   = str(row.get("code", ""))
    name   = str(row.get("name", ""))
    board  = str(row.get("board", detect_board(code)))
    pe     = row.get("issue_pe")

    sector = map_industry_to_sector(industry) if industry else "其他"

    heat_s,   heat_d   = _score_sector_heat(sector, flow_df)
    policy_s, policy_d = _score_policy(sector, name)
    mkt_s,    mkt_d    = _score_market_env(intl_df, global_data)
    val_s,    val_d    = _score_valuation(pe, sector)
    bonus_s,  bonus_d  = _board_bonus(board)

    base_score  = heat_s + policy_s + mkt_s + val_s
    total_score = base_score + bonus_s

    if total_score >= 80:
        suggestion = "🟢 积极关注"
        suggestion_detail = "多项因子共振，打新性价比高，建议优先申购"
        color = "#00C851"
    elif total_score >= 65:
        suggestion = "🟡 适度参与"
        suggestion_detail = "基本面和板块环境较好，可正常申购"
        color = "#FFBB33"
    elif total_score >= 50:
        suggestion = "🟠 谨慎参与"
        suggestion_detail = "部分因子偏弱，可小仓位参与，注意首日风险"
        color = "#FF8800"
    else:
        suggestion = "🔴 建议观望"
        suggestion_detail = "当前时机或估值欠佳，建议等待更好时机"
        color = "#FF4444"

    return {
        "code":            code,
        "name":            name,
        "board":           board,
        "industry":        industry,
        "sector":          sector,
        "issue_pe":        pe,
        "total_score":     round(total_score, 1),
        "base_score":      round(base_score, 1),
        "board_bonus":     round(bonus_s, 1),
        "suggestion":      suggestion,
        "suggestion_detail": suggestion_detail,
        "color":           color,
        "scores": {
            "板块热度":    {"score": heat_s,   "max": 30, "detail": heat_d},
            "政策支持":    {"score": policy_s, "max": 25, "detail": policy_d},
            "市场环境":    {"score": mkt_s,    "max": 20, "detail": mkt_d},
            "估值吸引力":  {"score": val_s,    "max": 25, "detail": val_d},
            "板块规则奖励": {"score": bonus_s,  "max": 15, "detail": bonus_d},
        },
    }


# ══════════════════════════════════════════════════════════════════
# 批量分析
# ══════════════════════════════════════════════════════════════════

def analyze_all_ipos(days_ahead: int = 30,
                     flow_df: Optional[pd.DataFrame] = None,
                     intl_df: Optional[pd.DataFrame] = None,
                     global_data: Optional[dict] = None) -> pd.DataFrame:
    """
    获取并分析全部即将上市/近期申购新股，返回汇总 DataFrame。
    """
    ipo_df = fetch_upcoming_ipos(days_ahead)
    if ipo_df.empty:
        return pd.DataFrame()

    # 批量获取行业信息
    codes   = ipo_df["code"].dropna().astype(str).tolist()
    ind_map = batch_fetch_industries(codes, max_workers=6)

    results = []
    for _, row in ipo_df.iterrows():
        code     = str(row.get("code", ""))
        industry = ind_map.get(code, "")
        analysis = score_ipo(row, industry, flow_df, intl_df, global_data)
        results.append({
            **analysis,
            "apply_date": row.get("apply_date"),
            "list_date":  row.get("list_date"),
            "issue_price": row.get("issue_price"),
            "win_rate":   row.get("win_rate"),
            "status":     row.get("status", "未知"),
        })

    if not results:
        return pd.DataFrame()

    df_out = pd.DataFrame(results)
    df_out = df_out.sort_values("total_score", ascending=False).reset_index(drop=True)
    return df_out


# ══════════════════════════════════════════════════════════════════
# 历史打新收益统计（基于已上市新股）
# ══════════════════════════════════════════════════════════════════

def fetch_recent_ipo_performance(days_back: int = 90) -> pd.DataFrame:
    """
    获取近期已上市新股的首日表现（涨跌幅）。
    通过比较发行价和上市后的收盘价来计算首日涨幅。
    """
    try:
        import akshare as ak
        raw = ak.stock_new_ipo_cninfo()
        raw = raw.rename(columns={"证劵代码": "code", "证券简称": "name",
                                   "上市日期": "list_date", "发行价": "issue_price",
                                   "发行市盈率": "issue_pe"})
        raw["list_date"] = pd.to_datetime(raw["list_date"], errors="coerce")
        cutoff = pd.Timestamp.today() - pd.Timedelta(days=days_back)
        listed = raw[raw["list_date"].notna() & (raw["list_date"] >= cutoff)].copy()
        listed["board"] = listed["code"].apply(lambda x: detect_board(str(x)))
        return listed.reset_index(drop=True)
    except Exception as e:
        logger.warning(f"fetch_recent_ipo_performance: {e}")
        return pd.DataFrame()
