# -*- coding: utf-8 -*-
"""
板块资金流向分析模块
数据源：
  - 东方财富行业资金流向（akshare）—— 90 个行业实时净流入排名
  - 龙头股缓存聚合 —— 按我们自定义的 33 个板块汇总成交额/涨跌幅
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── 东方财富行业 → 我们的板块 关键词映射 ──────────────────────
# 用于把 akshare 90 行业对应到 SECTOR_LEADERS 的 33 个板块
EM_SECTOR_MAP = {
    "银行":       ["银行"],
    "保险证券":   ["保险", "证券", "金融"],
    "石油能源":   ["石油", "煤炭", "能源", "油气"],
    "新能源电池": ["电池", "锂电"],
    "光伏风电":   ["光伏", "风电", "新能源"],
    "半导体芯片": ["半导体", "芯片", "集成电路", "面板"],
    "消费电子":   ["消费电子", "电子元件", "电子化学品"],
    "家用电器":   ["家用电器", "电器"],
    "汽车整车":   ["汽车", "整车"],
    "汽车零部件": ["汽车零部件", "汽配"],
    "医药生物":   ["医药", "生物制品", "化学制药", "中药"],
    "医疗器械":   ["医疗器械", "医疗设备"],
    "食品饮料":   ["食品", "饮料", "白酒", "调味品"],
    "农林牧渔":   ["农业", "养殖", "渔业", "种植"],
    "化工":       ["化工", "化学", "塑料", "橡胶"],
    "钢铁":       ["钢铁", "特钢"],
    "有色金属":   ["有色金属", "黄金", "铜", "铝", "锂", "镍"],
    "建筑建材":   ["建筑", "建材", "水泥", "装饰"],
    "房地产":     ["房地产", "物业"],
    "电力公用":   ["电力", "公用事业", "水电"],
    "交通运输":   ["航运", "物流", "快递", "航空", "港口", "高铁"],
    "军工":       ["军工", "国防", "航空航天"],
    "通信":       ["通信", "5G", "电信"],
    "计算机软件": ["计算机", "软件", "IT"],
    "人工智能":   ["人工智能", "AI"],
    "机械设备":   ["机械", "工程机械"],
    "工业自动化": ["自动化", "机器人"],
    "零售商贸":   ["零售", "商贸", "免税"],
    "传媒游戏":   ["传媒", "游戏", "影视"],
    "医美消费":   ["医美", "美容"],
    "黄金珠宝":   ["黄金", "珠宝"],
    "纺织服装":   ["纺织", "服装"],
    "教育":       ["教育"],
}


def fetch_industry_fund_flow(period: str = "即时") -> pd.DataFrame:
    """
    获取东方财富行业资金流向排行
    period: '即时' | '3日' | '5日' | '10日'
    返回 DataFrame，列：行业, 涨跌幅%, 流入亿, 流出亿, 净流入亿, 净流入率%, 公司家数, 领涨股, 领涨股涨跌幅%
    """
    try:
        import akshare as ak
        df = ak.stock_fund_flow_industry(symbol=period)
        if df.empty:
            return pd.DataFrame()

        out = pd.DataFrame({
            "行业":       df["行业"],
            "涨跌幅%":    df["行业-涨跌幅"].round(2),
            "流入亿":     (df["流入资金"] / 1e0).round(2),   # 已是亿
            "流出亿":     (df["流出资金"] / 1e0).round(2),
            "净流入亿":   (df["净额"] / 1e0).round(2),
            "公司家数":   df["公司家数"],
            "领涨股":     df["领涨股"],
            "领涨涨跌%":  df["领涨股-涨跌幅"].round(2),
        })
        # 净流入率 = 净流入 / 流入总量
        total_flow = out["流入亿"] + out["流出亿"]
        out["净流入率%"] = (out["净流入亿"] / (total_flow + 1e-6) * 100).round(1)
        return out.sort_values("净流入亿", ascending=False).reset_index(drop=True)

    except Exception as e:
        logger.warning(f"fetch_industry_fund_flow({period}) 失败: {e}")
        return pd.DataFrame()


def fetch_concept_fund_flow(period: str = "即时") -> pd.DataFrame:
    """获取概念板块资金流向"""
    try:
        import akshare as ak
        df = ak.stock_fund_flow_concept(symbol=period)
        if df.empty:
            return pd.DataFrame()
        out = pd.DataFrame({
            "概念":       df["行业"],
            "涨跌幅%":    df["行业-涨跌幅"].round(2),
            "净流入亿":   df["净额"].round(2),
            "流入亿":     df["流入资金"].round(2),
            "公司家数":   df["公司家数"],
            "领涨股":     df["领涨股"],
            "领涨涨跌%":  df["领涨股-涨跌幅"].round(2),
        })
        return out.sort_values("净流入亿", ascending=False).reset_index(drop=True)
    except Exception as e:
        logger.warning(f"fetch_concept_fund_flow({period}) 失败: {e}")
        return pd.DataFrame()


def aggregate_watchlist_flow(cache: dict, sector_leaders: dict, name_map: dict) -> pd.DataFrame:
    """
    从已有股票缓存中聚合 SECTOR_LEADERS 自定义板块的资金数据。
    返回 DataFrame：板块, 股票数, 已加载数, 平均涨跌%, 总成交额亿, 净流入亿(估算),
                    买入信号数, 卖出信号数, 强度均值, 领涨股, 领涨幅%
    """
    rows = []
    for sector_name, stocks in sector_leaders.items():
        syms = list(dict.fromkeys(s for _, s in stocks))
        loaded = [s for s in syms if s in cache and not cache[s].get("df", pd.DataFrame()).empty]
        if not loaded:
            rows.append({
                "板块":       sector_name,
                "股票数":     len(syms),
                "已加载":     0,
                "平均涨跌%":  None,
                "成交额亿":   None,
                "净流入估亿":  None,
                "买入信号":   0,
                "卖出信号":   0,
                "强度均值":   None,
                "领涨股":     "—",
                "领涨幅%":    None,
            })
            continue

        chg_list, vol_list, score_list = [], [], []
        buy_cnt = sell_cnt = 0
        leader_sym, leader_name, leader_chg = "", "", -999.0

        for sym in loaded:
            data = cache[sym]
            df   = data.get("df", pd.DataFrame())
            if df.empty or len(df) < 2:
                continue

            close  = float(df["close"].iloc[-1])
            prev   = float(df["close"].iloc[-2])
            chg    = (close - prev) / prev * 100 if prev else 0.0

            # 成交额估算：close × volume（可能是手数）
            vol = df["volume"].iloc[-1] if "volume" in df.columns else 0
            turnover = close * float(vol) / 1e8   # 转亿元（近似）

            chg_list.append(chg)
            vol_list.append(turnover)
            score_list.append(data.get("score", 0))

            sig = (data.get("signal") or {}).get("signal", "WATCH")
            if sig == "BUY":
                buy_cnt += 1
            elif sig in ("SELL", "STOP_LOSS"):
                sell_cnt += 1

            if chg > leader_chg:
                leader_chg  = chg
                leader_name = name_map.get(sym, sym)
                leader_sym  = sym

        avg_chg    = round(float(np.mean(chg_list)), 2)   if chg_list   else None
        total_vol  = round(float(sum(vol_list)), 2)        if vol_list   else None
        avg_score  = round(float(np.mean(score_list)), 1)  if score_list else None

        # 净流入估算：涨幅越高 × 成交额 ≈ 买方强度（简单近似）
        if chg_list and vol_list:
            net_inflow = round(float(np.mean(chg_list)) / 100 * float(sum(vol_list)), 2)
        else:
            net_inflow = None

        rows.append({
            "板块":       sector_name,
            "股票数":     len(syms),
            "已加载":     len(loaded),
            "平均涨跌%":  avg_chg,
            "成交额亿":   total_vol,
            "净流入估亿":  net_inflow,
            "买入信号":   buy_cnt,
            "卖出信号":   sell_cnt,
            "强度均值":   avg_score,
            "领涨股":     leader_name,
            "领涨幅%":    round(leader_chg, 2) if leader_chg > -999 else None,
        })

    df_out = pd.DataFrame(rows)
    # 按净流入/平均涨跌排序
    sort_key = df_out["净流入估亿"].fillna(-999)
    return df_out.iloc[sort_key.argsort()[::-1]].reset_index(drop=True)


def get_hot_sectors(industry_df: pd.DataFrame, top_n: int = 10) -> list[dict]:
    """返回热门板块列表（净流入最高的 top_n）"""
    if industry_df.empty:
        return []
    top = industry_df.head(top_n)
    return top.to_dict("records")


def get_cold_sectors(industry_df: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """返回资金流出最多的板块"""
    if industry_df.empty:
        return []
    return industry_df.tail(top_n).iloc[::-1].to_dict("records")
