# -*- coding: utf-8 -*-
"""
公司深度分析报告模块
- 财报关键指标（yfinance）
- 行业对比分位（同板块股票均值）
- 个股舆情新闻（akshare + yfinance）
- AI 综合点评（Anthropic Claude API，降级为规则报告）
"""

import os
import logging
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 财报数据获取
# ══════════════════════════════════════════════════════════════════

def fetch_financials(symbol: str) -> dict:
    """
    从 yfinance 获取财务数据并计算关键指标。
    返回 dict 包含：info, metrics, income_annual, balance_annual, cashflow_annual
    """
    try:
        ticker  = yf.Ticker(symbol)
        info    = ticker.info or {}

        # ── 原始报表 ────────────────────────────────────────────
        try:
            income_annual   = ticker.financials        # 列=年份，行=科目
        except Exception:
            income_annual   = pd.DataFrame()
        try:
            balance_annual  = ticker.balance_sheet
        except Exception:
            balance_annual  = pd.DataFrame()
        try:
            cashflow_annual = ticker.cashflow
        except Exception:
            cashflow_annual = pd.DataFrame()

        # ── 计算增长率（最新 vs 上一年） ─────────────────────────
        def _yoy(stmt, row_key):
            try:
                row = stmt.loc[row_key]
                vals = row.dropna().values
                if len(vals) >= 2:
                    new, old = float(vals[0]), float(vals[1])
                    return round((new - old) / abs(old) * 100, 1) if old else None
            except Exception:
                pass
            return None

        revenue_yoy  = _yoy(income_annual, "Total Revenue")
        netinc_yoy   = _yoy(income_annual, "Net Income")
        eps_yoy      = _yoy(income_annual, "Basic EPS") if "Basic EPS" in income_annual.index else None
        fcf_yoy      = _yoy(cashflow_annual, "Free Cash Flow") if "Free Cash Flow" in cashflow_annual.index else None

        # ── 最新财务数值 ─────────────────────────────────────────
        def _latest(stmt, key):
            try:
                row = stmt.loc[key]
                return float(row.dropna().iloc[0])
            except Exception:
                return None

        total_revenue  = _latest(income_annual,   "Total Revenue")
        net_income     = _latest(income_annual,   "Net Income")
        operating_inc  = _latest(income_annual,   "Operating Income")
        gross_profit   = _latest(income_annual,   "Gross Profit")
        total_assets   = _latest(balance_annual,  "Total Assets")
        total_equity   = _latest(balance_annual,  "Stockholders Equity")
        total_debt     = _latest(balance_annual,  "Total Debt") if "Total Debt" in balance_annual.index else None
        current_assets = _latest(balance_annual,  "Current Assets") if "Current Assets" in balance_annual.index else None
        current_liab   = _latest(balance_annual,  "Current Liabilities") if "Current Liabilities" in balance_annual.index else None
        oper_cashflow  = _latest(cashflow_annual, "Operating Cash Flow") if "Operating Cash Flow" in cashflow_annual.index else None

        # ── 计算衍生指标 ─────────────────────────────────────────
        def _safe_div(a, b):
            try:
                return round(a / b, 4) if a is not None and b and b != 0 else None
            except Exception:
                return None

        roe            = _safe_div(net_income, total_equity)
        roa            = _safe_div(net_income, total_assets)
        gross_margin   = _safe_div(gross_profit, total_revenue)
        op_margin      = _safe_div(operating_inc, total_revenue)
        net_margin     = _safe_div(net_income, total_revenue)
        debt_to_equity = _safe_div(total_debt, total_equity)
        current_ratio  = _safe_div(current_assets, current_liab)
        asset_turnover = _safe_div(total_revenue, total_assets)
        cash_ratio     = _safe_div(oper_cashflow, total_revenue)

        metrics = {
            # 估值
            "pe_ratio":        _safe_num(info.get("trailingPE")),
            "forward_pe":      _safe_num(info.get("forwardPE")),
            "pb_ratio":        _safe_num(info.get("priceToBook")),
            "ps_ratio":        _safe_num(info.get("priceToSalesTrailingTwelveMonths")),
            "ev_ebitda":       _safe_num(info.get("enterpriseToEbitda")),
            "market_cap":      info.get("marketCap"),
            # 盈利能力
            "roe":             roe,
            "roa":             roa,
            "gross_margin":    gross_margin,
            "op_margin":       op_margin,
            "net_margin":      net_margin,
            # 成长性
            "revenue_yoy":     revenue_yoy,
            "netinc_yoy":      netinc_yoy,
            "eps_yoy":         eps_yoy,
            "fcf_yoy":         fcf_yoy,
            # 财务健康
            "current_ratio":   current_ratio,
            "debt_to_equity":  debt_to_equity,
            "asset_turnover":  asset_turnover,
            "cash_ratio":      cash_ratio,
            # 股息
            "dividend_yield":  _safe_num(info.get("dividendYield")),
            "payout_ratio":    _safe_num(info.get("payoutRatio")),
            # 原始数值（亿元）
            "total_revenue":   _to_yi(total_revenue),
            "net_income":      _to_yi(net_income),
            "total_assets":    _to_yi(total_assets),
            "total_equity":    _to_yi(total_equity),
            "total_debt":      _to_yi(total_debt),
            "oper_cashflow":   _to_yi(oper_cashflow),
        }

        return {
            "info":             info,
            "metrics":          metrics,
            "income_annual":    income_annual,
            "balance_annual":   balance_annual,
            "cashflow_annual":  cashflow_annual,
        }

    except Exception as e:
        logger.warning(f"[{symbol}] fetch_financials 失败: {e}")
        return {"info": {}, "metrics": {}, "income_annual": pd.DataFrame(),
                "balance_annual": pd.DataFrame(), "cashflow_annual": pd.DataFrame()}


def _safe_num(v):
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except Exception:
        return None


def _to_yi(v):
    """转换为亿元，保留2位小数"""
    if v is None:
        return None
    try:
        return round(float(v) / 1e8, 2)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
# 收入/利润多年趋势
# ══════════════════════════════════════════════════════════════════

def fetch_trend_data(symbol: str, years: int = 4) -> dict:
    """返回近 N 年的营收/净利润/现金流趋势（用于折线图）"""
    try:
        ticker = yf.Ticker(symbol)
        inc    = ticker.financials
        cf     = ticker.cashflow

        def _series(stmt, key, n=years):
            try:
                row  = stmt.loc[key].dropna()
                cols = row.index[:n]
                return {
                    "dates":  [str(c)[:7] for c in cols],
                    "values": [_to_yi(row[c]) for c in cols],
                }
            except Exception:
                return {"dates": [], "values": []}

        return {
            "revenue":      _series(inc, "Total Revenue"),
            "net_income":   _series(inc, "Net Income"),
            "gross_profit": _series(inc, "Gross Profit"),
            "oper_cf":      _series(cf,  "Operating Cash Flow") if not cf.empty else {"dates": [], "values": []},
        }
    except Exception as e:
        logger.warning(f"[{symbol}] fetch_trend_data 失败: {e}")
        return {}


# ══════════════════════════════════════════════════════════════════
# 个股舆情新闻
# ══════════════════════════════════════════════════════════════════

# 正面关键词
_POS_KW = [
    "增长", "超预期", "利好", "突破", "创新高", "强劲", "回升", "复苏",
    "超额", "大幅增长", "大涨", "涨停", "增持", "买入", "目标价上调",
    "合同", "订单", "中标", "战略合作", "新品发布", "扩产", "降本",
    "业绩超预期", "净利润增长", "营收增长", "分红", "回购", "举牌",
    "获批", "利润增加", "毛利率提升", "现金流改善", "负债率下降",
]
_NEG_KW = [
    "下跌", "亏损", "利空", "创新低", "疲软", "暴跌", "大跌", "跌停",
    "减持", "诉讼", "违规", "处罚", "调查", "立案", "退市警示", "ST",
    "业绩不及预期", "净利润下滑", "营收下滑", "裁员", "破产", "债务",
    "违约", "监管处罚", "证监会", "财务造假", "负面", "风险提示",
    "毛利率下降", "现金流恶化", "高负债", "质押爆仓", "商誉减值",
]


def _sentiment_score(text: str) -> tuple[int, str]:
    pos = sum(1 for k in _POS_KW if k in text)
    neg = sum(1 for k in _NEG_KW if k in text)
    net = pos - neg
    if net >= 2:   label = "正面"
    elif net >= 1: label = "偏正"
    elif net <= -2: label = "负面"
    elif net <= -1: label = "偏负"
    else:          label = "中性"
    return net, label


def fetch_stock_news(symbol: str, cn_name: str = "", limit: int = 30) -> list[dict]:
    """
    获取个股相关新闻。
    优先：akshare stock_news_em
    备用：yfinance .news（英文）
    """
    code = symbol.split(".")[0]
    news_list = []

    # ── 来源1：东方财富个股新闻 ──────────────────────────────────
    try:
        import akshare as ak
        df = ak.stock_news_em(symbol=code)
        if not df.empty:
            for _, row in df.head(limit).iterrows():
                title   = str(row.get("新闻标题", "") or row.get("title", ""))
                content = str(row.get("新闻内容", "") or row.get("content", ""))
                pub     = str(row.get("发布时间", "") or row.get("pub_time", ""))
                link    = str(row.get("新闻链接", "") or row.get("url", ""))
                sc, sl  = _sentiment_score(title + content[:200])
                news_list.append({
                    "source": "东方财富",
                    "title":  title,
                    "summary": content[:300] if content else title,
                    "pub_time": pub,
                    "link":   link,
                    "sentiment": sl,
                    "score":  sc,
                })
    except Exception as e:
        logger.debug(f"akshare stock_news_em({code}): {e}")

    # ── 来源2：yfinance news ──────────────────────────────────────
    if len(news_list) < 5:
        try:
            ticker = yf.Ticker(symbol)
            yf_news = ticker.news or []
            for item in yf_news[:limit]:
                title   = item.get("title", "")
                pub_ts  = item.get("providerPublishTime", 0)
                link    = item.get("link", "")
                pub_str = datetime.fromtimestamp(pub_ts).strftime("%Y-%m-%d %H:%M") if pub_ts else ""
                sc, sl  = _sentiment_score(title)
                news_list.append({
                    "source": item.get("publisher", "yfinance"),
                    "title":  title,
                    "summary": title,
                    "pub_time": pub_str,
                    "link":   link,
                    "sentiment": sl,
                    "score":  sc,
                })
        except Exception as e:
            logger.debug(f"yfinance news({symbol}): {e}")

    # ── 来源3：akshare 个股研报摘要 ───────────────────────────────
    try:
        import akshare as ak
        df_r = ak.stock_research_report_em(symbol=code)
        if not df_r.empty:
            for _, row in df_r.head(10).iterrows():
                title = str(row.get("报告标题", ""))
                org   = str(row.get("机构名称", ""))
                rating = str(row.get("最新评级", ""))
                pub   = str(row.get("发布日期", ""))
                sc, sl = _sentiment_score(title + rating)
                news_list.append({
                    "source": f"研报·{org}",
                    "title":  f"[{rating}] {title}",
                    "summary": f"{org} | {rating}",
                    "pub_time": pub,
                    "link":   "",
                    "sentiment": "正面" if rating in ("买入", "强烈推荐", "增持") else
                                 "负面" if rating in ("卖出", "减持", "回避") else sl,
                    "score":  sc,
                })
    except Exception as e:
        logger.debug(f"stock_research_report_em({code}): {e}")

    return news_list


def aggregate_sentiment(news_list: list[dict]) -> dict:
    """汇总舆情统计"""
    if not news_list:
        return {"positive": 0, "negative": 0, "neutral": 0,
                "avg_score": 0, "overall": "中性", "total": 0}

    counts = {"正面": 0, "偏正": 0, "中性": 0, "偏负": 0, "负面": 0}
    scores = []
    for n in news_list:
        counts[n.get("sentiment", "中性")] = counts.get(n.get("sentiment", "中性"), 0) + 1
        scores.append(n.get("score", 0))

    positive = counts["正面"] + counts["偏正"]
    negative = counts["负面"] + counts["偏负"]
    neutral  = counts["中性"]
    avg      = round(np.mean(scores), 2) if scores else 0

    if avg >= 1.5:   overall = "强势利好"
    elif avg >= 0.5: overall = "偏多"
    elif avg <= -1.5: overall = "强势利空"
    elif avg <= -0.5: overall = "偏空"
    else:            overall = "中性"

    return {
        "positive": positive,
        "negative": negative,
        "neutral":  neutral,
        "avg_score": avg,
        "overall":  overall,
        "total":    len(news_list),
        "counts":   counts,
    }


# ══════════════════════════════════════════════════════════════════
# AI 报告生成（Claude API，降级到规则报告）
# ══════════════════════════════════════════════════════════════════

def generate_ai_report(
    symbol: str,
    cn_name: str,
    metrics: dict,
    sentiment: dict,
    news_list: list[dict],
    price_data: dict,
    sector: str = "",
    api_key: str = "",
) -> str:
    """
    调用 Claude API 生成综合分析报告。
    若 API 不可用则返回规则生成的报告。
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if key:
        try:
            return _claude_report(symbol, cn_name, metrics, sentiment, news_list, price_data, sector, key)
        except Exception as e:
            logger.warning(f"Claude API 报告失败，降级到规则报告: {e}")

    return _rule_report(symbol, cn_name, metrics, sentiment, price_data, sector)


def _build_prompt(symbol, cn_name, metrics, sentiment, news_list, price_data, sector):
    m = metrics

    def _fmt(v, pct=False, prefix=""):
        if v is None:
            return "N/A"
        if pct:
            return f"{v*100:.1f}%"
        return f"{prefix}{v}"

    top_news = "\n".join(
        f"  [{n['sentiment']}] {n['title'][:60]} ({n['source']})"
        for n in news_list[:8]
    )

    return f"""你是一位专业的A股股票分析师，请基于以下数据为股票 {cn_name}（{symbol}）撰写一份简洁的综合分析报告（中文，800字以内）。

## 基本信息
- 股票：{cn_name}（{symbol}）
- 板块：{sector or 'N/A'}
- 当前价格：{price_data.get('price', 'N/A')} 元
- 52周高/低：{price_data.get('high52w', 'N/A')} / {price_data.get('low52w', 'N/A')}
- 市值：{_fmt(m.get('market_cap'))} 元

## 估值指标
- 市盈率(PE)：{_fmt(m.get('pe_ratio'))}  前瞻PE：{_fmt(m.get('forward_pe'))}
- 市净率(PB)：{_fmt(m.get('pb_ratio'))}
- EV/EBITDA：{_fmt(m.get('ev_ebitda'))}

## 盈利能力
- ROE：{_fmt(m.get('roe'), pct=True)}   ROA：{_fmt(m.get('roa'), pct=True)}
- 毛利率：{_fmt(m.get('gross_margin'), pct=True)}
- 净利率：{_fmt(m.get('net_margin'), pct=True)}

## 成长性（同比）
- 营收增长：{_fmt(m.get('revenue_yoy'))}%   净利增长：{_fmt(m.get('netinc_yoy'))}%
- EPS增长：{_fmt(m.get('eps_yoy'))}%

## 财务健康
- 资产负债率 = 债务/权益：{_fmt(m.get('debt_to_equity'))}
- 流动比率：{_fmt(m.get('current_ratio'))}
- 经营现金流/营收：{_fmt(m.get('cash_ratio'), pct=True)}

## 舆情分析（共 {sentiment['total']} 条新闻）
- 正面 {sentiment['positive']} | 负面 {sentiment['negative']} | 中性 {sentiment['neutral']}
- 平均情绪分：{sentiment['avg_score']}  整体基调：{sentiment['overall']}

## 近期重要新闻摘要
{top_news}

---
请按以下结构输出报告：
1. **公司概况**（2-3句，描述主营业务和市场地位）
2. **财务分析**（结合估值、盈利、成长、健康四个维度给出判断）
3. **舆情分析**（解读近期新闻对公司的影响，区分正面/负面催化剂）
4. **风险提示**（列出2-3个主要风险）
5. **综合评级**（给出：强烈推荐/推荐/中性/回避/强烈回避，并简述理由）

要求：语言专业简洁，数据支撑结论，不得编造数据，对于 N/A 的指标跳过即可。"""


def _claude_report(symbol, cn_name, metrics, sentiment, news_list, price_data, sector, api_key):
    import anthropic
    client  = anthropic.Anthropic(api_key=api_key)
    prompt  = _build_prompt(symbol, cn_name, metrics, sentiment, news_list, price_data, sector)
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def _rule_report(symbol, cn_name, metrics, sentiment, price_data, sector):
    """规则生成简单报告（无 API Key 时降级）"""
    m = metrics
    lines = [f"## {cn_name}（{symbol}）综合分析报告\n",
             f"> 板块：{sector or 'N/A'}  |  生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]

    # 估值评价
    pe = m.get("pe_ratio")
    pb = m.get("pb_ratio")
    val_comments = []
    if pe is not None:
        if   pe < 15:  val_comments.append(f"PE({pe:.1f}x)处于低估区间")
        elif pe < 30:  val_comments.append(f"PE({pe:.1f}x)估值合理")
        else:          val_comments.append(f"PE({pe:.1f}x)估值偏高")
    if pb is not None:
        if   pb < 1:   val_comments.append(f"PB({pb:.2f}x)低于净资产")
        elif pb < 3:   val_comments.append(f"PB({pb:.2f}x)正常范围")
        else:          val_comments.append(f"PB({pb:.2f}x)溢价较高")
    lines.append("### 📊 估值分析")
    lines.append("，".join(val_comments) if val_comments else "估值数据暂缺。")

    # 盈利
    roe   = m.get("roe")
    nm    = m.get("net_margin")
    prof_comments = []
    if roe is not None:
        if   roe > 0.2:  prof_comments.append(f"ROE({roe*100:.1f}%)优秀")
        elif roe > 0.1:  prof_comments.append(f"ROE({roe*100:.1f}%)良好")
        elif roe > 0:    prof_comments.append(f"ROE({roe*100:.1f}%)偏低")
        else:            prof_comments.append(f"ROE({roe*100:.1f}%)亏损")
    if nm is not None:
        prof_comments.append(f"净利率{nm*100:.1f}%")
    lines.append("\n### 💰 盈利能力")
    lines.append("，".join(prof_comments) if prof_comments else "盈利数据暂缺。")

    # 成长
    ryoy = m.get("revenue_yoy")
    nyoy = m.get("netinc_yoy")
    grow_comments = []
    if ryoy is not None:
        grow_comments.append(f"营收同比{'增长' if ryoy > 0 else '下滑'}{abs(ryoy):.1f}%")
    if nyoy is not None:
        grow_comments.append(f"净利同比{'增长' if nyoy > 0 else '下滑'}{abs(nyoy):.1f}%")
    lines.append("\n### 📈 成长性")
    lines.append("，".join(grow_comments) if grow_comments else "成长数据暂缺。")

    # 舆情
    lines.append("\n### 📰 舆情分析")
    lines.append(
        f"共收录 {sentiment['total']} 条相关新闻，"
        f"正面 {sentiment['positive']} 条，负面 {sentiment['negative']} 条，"
        f"整体情绪：**{sentiment['overall']}**（均分 {sentiment['avg_score']:.1f}）。"
    )

    # 综合评级
    score = 0
    if pe is not None and pe < 25:  score += 1
    if pe is not None and pe > 50:  score -= 1
    if roe is not None and roe > 0.15: score += 1
    if roe is not None and roe < 0:    score -= 2
    if ryoy is not None and ryoy > 10: score += 1
    if ryoy is not None and ryoy < -10: score -= 1
    score += round(sentiment["avg_score"])

    if score >= 3:   rating = "推荐"
    elif score >= 1: rating = "中性偏多"
    elif score == 0: rating = "中性"
    elif score >= -2: rating = "中性偏空"
    else:            rating = "回避"

    lines.append(f"\n### ⭐ 综合评级：{rating}")
    lines.append(f"\n> *注：本报告为规则引擎自动生成，如需 AI 深度分析请配置 ANTHROPIC_API_KEY*")

    return "\n\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# 行业对比（同板块均值）
# ══════════════════════════════════════════════════════════════════

def fetch_sector_comparison(symbols: list[str], target_symbol: str) -> pd.DataFrame:
    """
    对一组同板块股票批量取 yfinance info，
    返回 DataFrame 以便和目标公司对比。
    """
    rows = []
    for sym in symbols[:12]:   # 限制数量避免太慢
        try:
            info = yf.Ticker(sym).info or {}
            rows.append({
                "代码":    sym,
                "PE":      _safe_num(info.get("trailingPE")),
                "PB":      _safe_num(info.get("priceToBook")),
                "ROE%":    round(float(info.get("returnOnEquity", 0) or 0) * 100, 1),
                "净利率%": round(float(info.get("profitMargins", 0) or 0) * 100, 1),
                "股息率%": round(float(info.get("dividendYield", 0) or 0) * 100, 2),
                "市值(亿)": _to_yi(info.get("marketCap")),
                "是否目标":  sym == target_symbol,
            })
        except Exception:
            pass
    return pd.DataFrame(rows)
