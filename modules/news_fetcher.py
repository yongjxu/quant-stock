# -*- coding: utf-8 -*-
"""
新闻抓取与情绪分析模块
数据源：东方财富快讯、上期所资讯、feedparser RSS、yfinance news
"""

import logging
import time
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ── 情绪关键词 ─────────────────────────────────────────────────
BULL_KEYWORDS = [
    "增长", "扩张", "提升", "超预期", "放宽", "刺激", "补贴", "降税",
    "降息", "利好", "突破", "创新高", "强劲", "回升", "复苏", "超额",
    "增加", "扩大", "加速", "鼓励", "支持", "积极", "上涨", "大涨",
    "好于预期", "超出预期", "重磅", "新高", "减税", "降准", "宽松",
]
BEAR_KEYWORDS = [
    "下跌", "收缩", "制裁", "关税", "风险", "警告", "下调", "暂停",
    "违约", "利空", "创新低", "疲软", "萎缩", "减少", "下滑", "暴跌",
    "大跌", "崩盘", "危机", "衰退", "通胀", "加息", "收紧", "亏损",
    "不及预期", "低于预期", "恶化", "债务", "违约", "重挫",
]

# ── 国内政策关键词（用于政策新闻识别） ────────────────────────
POLICY_KEYWORDS = [
    "国务院", "中央", "政策", "部署", "发改委", "财政部", "人民银行",
    "央行", "两会", "政府工作报告", "五年规划", "改革", "监管",
    "证监会", "银保监", "工信部", "商务部", "外交部", "人大",
]

# ── 国际新闻关键词 ────────────────────────────────────────────
INTL_KEYWORDS = [
    "美联储", "美国", "欧洲", "日本", "英国", "美股", "纳斯达克",
    "道琼斯", "标普500", "特朗普", "拜登", "关税", "制裁", "G7",
    "G20", "OPEC", "美元", "欧元", "日元", "油价", "美债",
]


def _score_sentiment(text: str) -> tuple[int, str]:
    """返回 (净情绪分, 标签)。+N=利好，-N=利空，0=中性"""
    bull = sum(1 for k in BULL_KEYWORDS if k in text)
    bear = sum(1 for k in BEAR_KEYWORDS if k in text)
    net = bull - bear
    if net >= 2:
        label = "利好"
    elif net <= -2:
        label = "利空"
    elif net == 1:
        label = "偏多"
    elif net == -1:
        label = "偏空"
    else:
        label = "中性"
    return net, label


def _classify_news(title: str, content: str = "") -> str:
    """判断新闻类别：国内政策 / 国际动态 / 大宗商品 / 市场资讯"""
    combined = title + content
    commodity_kw = ["期货", "大宗", "原油", "黄金", "铜", "铁矿", "螺纹", "煤炭",
                    "天然气", "棉花", "大豆", "白糖", "橡胶", "铝", "锌", "OPEC"]
    if any(k in combined for k in commodity_kw):
        return "大宗商品"
    if any(k in combined for k in POLICY_KEYWORDS):
        return "国内政策"
    if any(k in combined for k in INTL_KEYWORDS):
        return "国际动态"
    return "市场资讯"


# ── 数据源 1：东方财富全球财经快讯 ────────────────────────────
def fetch_em_global_news(limit: int = 60) -> list[dict]:
    try:
        import akshare as ak
        df = ak.stock_info_global_em()
        if df.empty:
            return []
        records = []
        for _, row in df.head(limit).iterrows():
            title   = str(row.get("标题", ""))
            summary = str(row.get("摘要", ""))
            pub_str = str(row.get("发布时间", ""))
            link    = str(row.get("链接", ""))
            score, sentiment = _score_sentiment(title + summary)
            category = _classify_news(title, summary)
            records.append({
                "source":    "东方财富",
                "category":  category,
                "title":     title,
                "summary":   summary[:200] if summary else title[:200],
                "pub_time":  pub_str,
                "link":      link,
                "sentiment": sentiment,
                "score":     score,
            })
        return records
    except Exception as e:
        logger.warning(f"fetch_em_global_news 失败: {e}")
        return []


# ── 数据源 2：上期所资讯（大宗商品相关） ──────────────────────
def fetch_shmet_news(limit: int = 30) -> list[dict]:
    try:
        import akshare as ak
        df = ak.futures_news_shmet()
        if df.empty:
            return []
        records = []
        for _, row in df.head(limit).iterrows():
            content = str(row.get("内容", ""))
            pub_str = str(row.get("发布时间", ""))
            # 提取标题（第一句话，不超过50字）
            title = content[:60].split("】")[-1].split("。")[0][:60] if content else ""
            score, sentiment = _score_sentiment(content)
            records.append({
                "source":    "上期所SHMET",
                "category":  "大宗商品",
                "title":     title,
                "summary":   content[:250],
                "pub_time":  pub_str,
                "link":      "",
                "sentiment": sentiment,
                "score":     score,
            })
        return records
    except Exception as e:
        logger.warning(f"fetch_shmet_news 失败: {e}")
        return []


# ── 数据源 3：个股新闻（东方财富） ────────────────────────────
def fetch_stock_news(symbol: str, limit: int = 20) -> list[dict]:
    """获取指定股票的新闻"""
    try:
        import akshare as ak
        # 去掉交易所后缀
        code = symbol.split(".")[0]
        df = ak.stock_news_em(symbol=code)
        if df.empty:
            return []
        records = []
        for _, row in df.head(limit).iterrows():
            title   = str(row.get("新闻标题", ""))
            content = str(row.get("新闻内容", ""))
            pub_str = str(row.get("发布时间", ""))
            source  = str(row.get("文章来源", ""))
            link    = str(row.get("新闻链接", ""))
            score, sentiment = _score_sentiment(title + content[:200])
            records.append({
                "source":    source or "东方财富",
                "category":  "个股",
                "title":     title,
                "summary":   content[:200] if content else title,
                "pub_time":  pub_str,
                "link":      link,
                "sentiment": sentiment,
                "score":     score,
                "symbol":    symbol,
            })
        return records
    except Exception as e:
        logger.warning(f"fetch_stock_news({symbol}) 失败: {e}")
        return []


# ── 数据源 4：RSS 国际财经新闻 ────────────────────────────────
RSS_FEEDS = {
    "路透中文": "https://cn.reuters.com/rssFeed/marketsNews",
    "彭博中文": "https://feeds.bloomberg.com/markets/news.rss",
    "FT中文":   "https://www.ftchinese.com/rss/news",
    "华尔街日报": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
}


def fetch_rss_news(limit_per_feed: int = 10) -> list[dict]:
    try:
        import feedparser
    except ImportError:
        return []
    records = []
    for source, url in RSS_FEEDS.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:limit_per_feed]:
                title   = entry.get("title", "")
                summary = entry.get("summary", "")[:300]
                link    = entry.get("link", "")
                pub     = entry.get("published", "")
                score, sentiment = _score_sentiment(title + summary)
                category = _classify_news(title, summary)
                records.append({
                    "source":    source,
                    "category":  category,
                    "title":     title,
                    "summary":   summary,
                    "pub_time":  pub,
                    "link":      link,
                    "sentiment": sentiment,
                    "score":     score,
                })
        except Exception:
            pass
    return records


# ── 汇总接口 ──────────────────────────────────────────────────
def fetch_all_news(include_rss: bool = True) -> pd.DataFrame:
    """拉取所有来源，合并去重，返回 DataFrame"""
    records = []
    records += fetch_em_global_news(80)
    records += fetch_shmet_news(40)
    if include_rss:
        records += fetch_rss_news(10)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # 去重（同标题）
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    return df


# ── 新闻摘要统计 ──────────────────────────────────────────────
def summarize_news(df: pd.DataFrame) -> dict:
    """返回各类情绪统计"""
    if df.empty:
        return {}
    return {
        "total":    len(df),
        "bull":     int((df["sentiment"].isin(["利好","偏多"])).sum()),
        "bear":     int((df["sentiment"].isin(["利空","偏空"])).sum()),
        "neutral":  int((df["sentiment"] == "中性").sum()),
        "by_category": df["category"].value_counts().to_dict(),
    }
