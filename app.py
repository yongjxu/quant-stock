# -*- coding: utf-8 -*-
"""
沪深股市量化监控分析工具 v1.0
商用级 · Streamlit Web 界面 · 支持24小时后台运行

启动命令：streamlit run app.py
"""

# ══════════════════════════════════════════════════════════════════
# 标准库 & 第三方库导入
# ══════════════════════════════════════════════════════════════════
import os
import sys
import logging
import warnings
import time
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# 确保 modules 包在搜索路径中
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# ── 项目模块 ──────────────────────────────────────────────────────
from modules.redis_cache import (
    mget_stock_cache, get_stock_cache, set_stock_cache,
    get_global_cache,  set_global_cache,
    flush_all as redis_flush_all,
    cache_stats as redis_cache_stats,
)
from config import DEFAULT_STOCKS, GLOBAL_INDICES, DEFAULT_PARAMS, COLORS
from modules.data_fetcher import get_stock_data, get_global_indices, get_stock_info
from modules.indicators   import calculate_all_indicators, get_support_resistance
from modules.strategy     import (detect_market_type, generate_signal,
                                   calculate_market_score, get_position_advice,
                                   calculate_stop_levels, get_global_linkage_text)
from modules.ml_model        import QuantMLModel
from modules.backtest        import run_backtest
from modules.utils           import (save_stock_list, load_stock_list,
                                      save_stock_names, load_stock_names, get_stock_cn_name,
                                      save_trade_log, load_trade_log, trade_log_to_df,
                                      save_alert, load_alerts,
                                      export_excel, export_csv,
                                      fmt_pct, fmt_price, fmt_vol,
                                      signal_color, signal_text,
                                      market_type_text, market_type_emoji)
from modules.policy_analyzer import (get_all_policies, get_policies_by_category,
                                      get_policy_categories, get_all_policy_stocks,
                                      get_key_research_symbols, get_risk_symbols,
                                      get_policy_for_stock, score_policy_impact,
                                      get_intensity_stars, DIRECTION_COLOR, CATEGORY_ICON)
from modules import db as _db

# ══════════════════════════════════════════════════════════════════
# 日志配置
# ══════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# Streamlit 页面配置（必须是第一个 st 调用）
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="A股量化监控工具",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "沪深股市量化监控分析工具 v1.0 | 仅供学习研究，不构成投资建议",
    },
)

# ══════════════════════════════════════════════════════════════════
# 全局 CSS（深色主题 + 响应式）
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── 全局 ── */
html, body, [class*="css"] { font-family: "PingFang SC", "Microsoft YaHei", sans-serif; }

/* ── 指标卡片 ── */
.metric-card {
    background: #1e2130;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 8px;
    border-left: 4px solid #33B5E5;
}
.metric-card.buy    { border-left-color: #00C851; }
.metric-card.sell   { border-left-color: #FF4444; }
.metric-card.watch  { border-left-color: #FFBB33; }
.metric-card.hold   { border-left-color: #33B5E5; }

/* ── 信号标签 ── */
.sig-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-weight: 700;
    font-size: 13px;
    color: #fff;
}
.sig-buy    { background: #00C851; }
.sig-sell   { background: #FF4444; }
.sig-watch  { background: #FFBB33; color: #222; }
.sig-hold   { background: #33B5E5; }
.sig-stop   { background: #FF0000; }

/* ── 行情类型标签 ── */
.mt-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 8px;
    font-size: 12px;
    background: #2d3147;
    color: #ccc;
}

/* ── 评分条 ── */
.score-bar-bg {
    background: #2d3147;
    border-radius: 6px;
    height: 12px;
    width: 100%;
}
.score-bar-fill {
    height: 12px;
    border-radius: 6px;
    background: linear-gradient(90deg, #33B5E5, #00C851);
}

/* ── 表格优化 ── */
.dataframe { font-size: 13px !important; }

/* ── 侧边栏 ── */
[data-testid="stSidebar"] { background: #161b2e; }

/* ── 标题 ── */
.main-title {
    font-size: 26px;
    font-weight: 700;
    background: linear-gradient(90deg, #33B5E5, #00C851);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.disclaimer {
    font-size: 11px;
    color: #888;
    padding: 4px 0;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# 监控列表（自选股）持久化
# ══════════════════════════════════════════════════════════════════
_WATCHLIST_PATH = os.path.join(BASE_DIR, "data", "watchlist.json")


def load_watchlist() -> set:
    try:
        with open(_WATCHLIST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return set(data) if isinstance(data, list) else set()
    except Exception:
        return set()


def save_watchlist(symbols: set):
    try:
        os.makedirs(os.path.dirname(_WATCHLIST_PATH), exist_ok=True)
        with open(_WATCHLIST_PATH, "w", encoding="utf-8") as f:
            json.dump(sorted(symbols), f, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"save_watchlist: {e}")


# ══════════════════════════════════════════════════════════════════
# Session State 初始化
# ══════════════════════════════════════════════════════════════════
def _init_state():
    defaults = {
        "stocks":         load_stock_list() or list(DEFAULT_STOCKS),
        "params":         dict(DEFAULT_PARAMS),
        "interval_label": "日线",
        "last_refresh":   None,
        "cache":          {},          # {symbol: {"df": df, "info": info, "signal": ...}}
        "global_data":    {},
        "ml_models":      {},          # {symbol: QuantMLModel}
        "alert_prices":   {},          # {symbol: {"high": None, "low": None}}
        "triggered_alerts": set(),
        "theme":          "dark",
        "selected_stock": None,
        "watchlist":      load_watchlist(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# 后台预热价格缓存（仅首次加载时执行）
if "price_cache_warmed" not in st.session_state:
    try:
        from modules.price_cache import warm_up as _pc_warmup
        _WARM_TICKERS = [
            "510300.SS","159919.SZ","510500.SS","159922.SZ","588000.SS",
            "513130.SS","513520.SS","159632.SZ","511990.SS","204001.SS",
            "601398.SS","1398.HK","601939.SS","0939.HK","601318.SS","2318.HK",
            "USDCNY=X","USDHKD=X",
        ]
        _pc_warmup(_WARM_TICKERS, period="15d")
    except Exception:
        pass
    st.session_state["price_cache_warmed"] = True


# ══════════════════════════════════════════════════════════════════
# 数据获取与缓存（带刷新控制）
# ══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_stock(symbol: str, interval_label: str):
    """带 Streamlit 缓存的数据获取（5分钟TTL）"""
    df = get_stock_data(symbol, interval_label)
    if not df.empty:
        df = calculate_all_indicators(df)
    return df


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_global():
    return get_global_indices()


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_intl_commodities_cached():
    """国际期货行情（5分钟缓存）"""
    try:
        from modules.commodities import fetch_intl_commodities
        return fetch_intl_commodities()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_dom_futures_cached():
    """国内期货实时行情（5分钟缓存）"""
    try:
        from modules.commodities import fetch_domestic_realtime
        return fetch_domestic_realtime()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=120, show_spinner=False)
def _get_sector_flow_df() -> pd.DataFrame:
    """行业资金流向表（2分钟缓存）"""
    try:
        from modules.sector_flow import fetch_industry_fund_flow
        return fetch_industry_fund_flow("即时")
    except Exception:
        return pd.DataFrame()


def _get_sym_sector(sym: str) -> str:
    """根据 SECTOR_LEADERS 查找股票所属自定义板块名"""
    try:
        from train_sector_leaders import SECTOR_LEADERS
        for sec_name, items in SECTOR_LEADERS.items():
            for _, s in items:
                if s == sym:
                    return sec_name
    except Exception:
        pass
    return ""


def _get_sector_flow_for_sym(sym: str, flow_df: pd.DataFrame = None) -> dict:
    """从已缓存的 flow_df 中查找个股板块的资金流向数据"""
    try:
        from modules.sector_flow import EM_SECTOR_MAP
        sector = _get_sym_sector(sym)
        if not sector:
            return {}
        em_keywords = EM_SECTOR_MAP.get(sector, [])
        if not em_keywords:
            return {}
        if flow_df is None or flow_df.empty:
            flow_df = _get_sector_flow_df()
        if flow_df.empty:
            return {}
        matched = flow_df[flow_df["行业"].apply(
            lambda x: any(kw in str(x) for kw in em_keywords)
        )]
        if matched.empty:
            return {}
        row = matched.iloc[0]
        total_rows = len(flow_df)
        rank_idx = flow_df.index[flow_df["行业"] == row["行业"]][0]
        rank_pct = 1.0 - rank_idx / max(total_rows - 1, 1)
        return {
            "net_flow":     float(row.get("净流入亿", 0) or 0),
            "net_flow_pct": float(row.get("净流入率%", 0) or 0),
            "avg_chg":      float(row.get("涨跌幅%", 0) or 0),
            "rank_pct":     round(rank_pct, 4),
        }
    except Exception as e:
        logger.debug(f"_get_sector_flow_for_sym({sym}): {e}")
        return {}


def _build_macro_data(sym: str,
                      gdata: dict = None,
                      flow_df: pd.DataFrame = None,
                      intl_df: pd.DataFrame = None,
                      dom_df:  pd.DataFrame = None) -> dict:
    """
    为单只股票构建完整宏观因子字典（含政策衰减 + 板块流向 + 海外市场 + 商品）。
    """
    try:
        from modules.macro_features import build_macro_features
        sector = _get_sym_sector(sym)
        sf_data = _get_sector_flow_for_sym(sym, flow_df)
        if intl_df is None:
            intl_df = _fetch_intl_commodities_cached()
        if dom_df is None:
            dom_df = _fetch_dom_futures_cached()
        return build_macro_features(
            symbol=sym, sector=sector,
            global_data=gdata,
            sector_flow_data=sf_data,
            intl_df=intl_df,
            dom_df=dom_df,
        )
    except Exception as e:
        logger.debug(f"_build_macro_data({sym}): {e}")
        return {}


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_stock_info_cached(symbol: str) -> dict:
    """股票基本信息（1小时缓存，避免每次重复请求 yfinance）"""
    return get_stock_info(symbol)


# 每批加载的股票数量
_LOAD_BATCH_SIZE = 25


def _process_one_stock(sym: str, interval_label: str, gdata: dict, params: dict) -> tuple:
    """单只股票的完整处理流水线，供并发调用"""
    try:
        df      = _fetch_stock(sym, interval_label)
        info    = _fetch_stock_info_cached(sym)          # 使用带缓存的版本
        cn_name = get_stock_cn_name(sym)
        if cn_name and cn_name != sym:
            info["cn_name"] = cn_name

        if df.empty:
            return sym, {"df": pd.DataFrame(), "info": info,
                         "signal": None, "market_type": None,
                         "score": 0, "ml": None, "stop": None}

        mtype    = detect_market_type(df, params)
        signal   = generate_signal(df, mtype, params)
        score    = calculate_market_score(df, gdata, params)
        position = get_position_advice(score, signal)
        stop     = calculate_stop_levels(df, signal, params)

        macro_data = _build_macro_data(sym, gdata)

        ml_model = QuantMLModel(sym)
        ml_pred  = ml_model.predict(df, macro_data=macro_data)

        return sym, {
            "df": df, "info": info, "signal": signal,
            "market_type": mtype, "score": score,
            "position": position, "stop": stop, "ml": ml_pred,
        }
    except Exception as e:
        logger.error(f"[{sym}] 处理失败: {e}")
        return sym, {"df": pd.DataFrame(), "info": {"cn_name": get_stock_cn_name(sym)},
                     "signal": None, "market_type": None, "score": 0, "ml": None, "stop": None}


def _load_batch(batch: list, existing_cache: dict) -> dict:
    """并发加载一批股票，优先从 Redis 读取，否则网络抓取后写入 Redis"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    interval_label = st.session_state.get("interval_label", "日线")
    gdata  = st.session_state.get("global_data", {})
    params = st.session_state["params"]
    new_cache = dict(existing_cache)

    # ── 先批量从 Redis 读取命中的股票 ─────────────────────────────
    redis_hit = mget_stock_cache(batch, interval_label)
    need_fetch = [s for s in batch if s not in redis_hit]
    for sym, result in redis_hit.items():
        new_cache[sym] = result
    logger.debug(f"[redis] 命中 {len(redis_hit)}/{len(batch)}，需网络抓取 {len(need_fetch)}")

    if not need_fetch:
        return new_cache

    # ── 未命中的才走网络抓取 ─────────────────────────────────────
    with ThreadPoolExecutor(max_workers=min(8, len(need_fetch))) as pool:
        futs = {pool.submit(_process_one_stock, sym, interval_label, gdata, params): sym
                for sym in need_fetch}
        def _handle_fut(fut):
            try:
                sym, result = fut.result()
            except Exception as _fe:
                logger.debug(f"[batch] future error: {_fe}")
                return
            new_cache[sym] = result
            set_stock_cache(sym, result, interval_label)
            df     = result.get("df", pd.DataFrame())
            signal = result.get("signal")
            info   = result.get("info", {})
            if not df.empty and signal:
                try:
                    _check_alerts(sym, df, signal)
                    if signal.get("signal") in ("BUY", "SELL", "STOP_LOSS"):
                        _auto_log_signal(sym, info, df, signal,
                                         result.get("market_type"), result.get("score", 0))
                except Exception:
                    pass
                try:
                    _db.upsert_stock_prices(sym, df, interval_label)
                    _db.upsert_latest_indicators(sym, df, interval_label)
                    price_now = float(df["close"].iloc[-1])
                    _db.insert_trade_signal(
                        symbol=sym, signal=signal,
                        market_type=result.get("market_type"), score=result.get("score", 0),
                        price=price_now, stop=result.get("stop"), position=result.get("position"),
                    )
                    _db.insert_ml_prediction(sym, result.get("ml"))
                except Exception as _db_err:
                    logger.debug(f"[{sym}] DB 写入失败: {_db_err}")

        try:
            for fut in as_completed(futs, timeout=30):
                _handle_fut(fut)
        except TimeoutError:
            done = [f for f in futs if f.done()]
            logger.warning(f"[batch] 超时，处理已完成 {len(done)}/{len(futs)} 个任务")
            for fut in done:
                _handle_fut(fut)

    return new_cache


def refresh_all_data(force: bool = False):
    """
    分批渐进加载：每次只加载一批（_LOAD_BATCH_SIZE 只），立即返回让 UI 渲染，
    剩余股票记录在 session_state["_pending_syms"] 中供下一批继续。
    force=True 时清空缓存重新全量加载。
    """
    all_stocks = st.session_state["stocks"]
    existing   = st.session_state.get("cache", {})

    # ── 强制刷新：清空 session + Redis 缓存 ─────────────────────────
    if force:
        existing = {}
        st.session_state["cache"]        = {}
        st.session_state["last_refresh"] = None
        st.session_state.pop("_pending_syms", None)
        try:
            n = redis_flush_all()
            logger.info(f"[redis] 强制刷新：已清除 {n} 个 Redis 缓存键")
        except Exception:
            pass

    # ── 判断是否需要任何加载 ──────────────────────────────────────
    last         = st.session_state.get("last_refresh")
    interval_min = st.session_state["params"].get("refresh_interval", 5)
    cache_fresh  = last and (datetime.now() - last).total_seconds() < interval_min * 60

    # 还有待加载的队列（上一批留下来的）
    pending = st.session_state.get("_pending_syms")

    if pending is None:
        # 新一轮加载：找出所有未缓存的股票
        uncached = [s for s in all_stocks
                    if s not in existing or existing[s].get("df", pd.DataFrame()).empty]
        if uncached:
            pending = uncached
        elif cache_fresh:
            return   # 缓存新鲜且无遗漏，什么都不做
        else:
            pending = all_stocks[:]   # 定时全量刷新

    if not pending:
        st.session_state.pop("_pending_syms", None)
        st.session_state["last_refresh"] = datetime.now()
        return

    # ── 全局指数（优先 Redis，否则网络，强制刷新跳过 Redis）────────
    if not st.session_state.get("global_data") or force:
        gdata = None if force else get_global_cache()
        if gdata:
            st.session_state["global_data"] = gdata
            logger.debug("[redis] 全局指数命中缓存")
        else:
            try:
                gdata = _fetch_global()
                st.session_state["global_data"] = gdata
                set_global_cache(gdata)
                try:
                    _db.upsert_global_market(gdata)
                except Exception:
                    pass
            except Exception as e:
                logger.warning(f"全球指数获取失败: {e}")

    # ── 优先加载自选股 ────────────────────────────────────────────
    watchlist = st.session_state.get("watchlist", set())
    priority  = [s for s in pending if s in watchlist]
    rest      = [s for s in pending if s not in watchlist]
    ordered   = priority + rest

    # 取本批
    batch     = ordered[:_LOAD_BATCH_SIZE]
    remaining = ordered[_LOAD_BATCH_SIZE:]

    # ── 并发加载本批 ──────────────────────────────────────────────
    new_cache = _load_batch(batch, existing)
    st.session_state["cache"] = new_cache

    # ── 更新进度 ──────────────────────────────────────────────────
    total_cnt  = len(all_stocks)
    loaded_cnt = sum(1 for s in all_stocks
                     if s in new_cache and not new_cache[s].get("df", pd.DataFrame()).empty)

    if remaining:
        st.session_state["_pending_syms"]   = remaining
        st.session_state["_load_progress"]  = (loaded_cnt, total_cnt)
    else:
        st.session_state.pop("_pending_syms",  None)
        st.session_state.pop("_load_progress", None)
        st.session_state["last_refresh"] = datetime.now()




def _check_alerts(sym: str, df: pd.DataFrame, signal: dict):
    """检查价格预警和信号预警"""
    if df.empty:
        return
    price = float(df["close"].iloc[-1])
    alert_cfg = st.session_state["alert_prices"].get(sym, {})

    alerts_fired = []

    # 价格上限预警
    high_lim = alert_cfg.get("high")
    if high_lim and price >= high_lim:
        key = f"{sym}_high_{high_lim}"
        if key not in st.session_state["triggered_alerts"]:
            alerts_fired.append(f"{sym} 价格({price:.2f}) 已触达上限预警({high_lim:.2f})")
            st.session_state["triggered_alerts"].add(key)

    # 价格下限预警
    low_lim = alert_cfg.get("low")
    if low_lim and price <= low_lim:
        key = f"{sym}_low_{low_lim}"
        if key not in st.session_state["triggered_alerts"]:
            alerts_fired.append(f"{sym} 价格({price:.2f}) 已触达下限预警({low_lim:.2f})")
            st.session_state["triggered_alerts"].add(key)

    # 信号预警（买入/卖出）
    sig = signal.get("signal", "")
    if sig in ("BUY", "SELL", "STOP_LOSS"):
        key = f"{sym}_sig_{sig}_{datetime.now().date()}"
        if key not in st.session_state["triggered_alerts"]:
            alerts_fired.append(f"{sym} 触发【{signal_text(sig)}】信号：{signal.get('reason','')[:50]}")
            st.session_state["triggered_alerts"].add(key)

    for msg in alerts_fired:
        save_alert({"symbol": sym, "message": msg, "price": price})


def _auto_log_signal(sym: str, info: dict, df: pd.DataFrame,
                     signal: dict, mtype: str, score: int):
    """将重要信号自动写入交易日志"""
    price = float(df["close"].iloc[-1])
    entry = {
        "symbol":      sym,
        "name":        info.get("name", sym),
        "signal":      signal.get("signal"),
        "signal_text": signal_text(signal.get("signal", "")),
        "market_type": market_type_text(mtype),
        "price":       price,
        "score":       score,
        "reason":      signal.get("reason", "")[:100],
        "strategy":    signal.get("strategy", ""),
        "source":      "自动",
    }
    save_trade_log(entry)


# ══════════════════════════════════════════════════════════════════
# 侧边栏
# ══════════════════════════════════════════════════════════════════

_NAV_PAGES = [
    "📊 行情监控",
    "🤖 AI 分析",
    "⚖️ 对冲套利",
    "⚡ 多策略套利",
    "💹 量化交易",
    "📈 策略回测",
    "🌐 市场热点",
    "🌍 海外市场",
]


def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="main-title">📊 A股量化监控</div>', unsafe_allow_html=True)
        st.markdown('<div class="disclaimer">⚠️ 仅供学习研究，不构成投资建议</div>', unsafe_allow_html=True)
        st.divider()

        # ── 主导航（持久化，不受 rerun 影响）─────────────────────
        if "_nav_page" not in st.session_state:
            st.session_state["_nav_page"] = _NAV_PAGES[0]
        st.session_state["_nav_page"] = st.radio(
            "导航",
            _NAV_PAGES,
            index=_NAV_PAGES.index(st.session_state["_nav_page"]),
            key="_nav_radio",
            label_visibility="collapsed",
        )
        st.divider()

        # ── 股票管理 ───────────────────────────────────────────────
        st.subheader("股票管理")
        total_watched = len(st.session_state["stocks"])
        st.caption(f"当前监控 **{total_watched}** 只 | 沪市.SS · 深市.SZ · 创业板.SZ · 科创板.SS")

        with st.expander("手动编辑监控列表", expanded=(total_watched <= 20)):
            stock_input = st.text_area(
                "每行一个股票代码",
                value="\n".join(st.session_state["stocks"]),
                height=min(200, max(80, total_watched * 18)),
                key="stock_input_area",
            )
            col1, col2 = st.columns(2)
            with col1:
                if st.button("更新列表", use_container_width=True):
                    new_stocks = list(dict.fromkeys(
                        s.strip().upper() for s in stock_input.splitlines() if s.strip()
                    ))
                    if new_stocks:
                        st.session_state["stocks"] = new_stocks
                        save_stock_list(new_stocks)
                        _fetch_stock.clear()
                        st.success(f"已更新 {len(new_stocks)} 只")
                        st.rerun()
            with col2:
                if st.button("立即刷新", use_container_width=True, type="primary"):
                    _fetch_stock.clear()
                    _fetch_global.clear()
                    refresh_all_data(force=True)
                    st.success("数据已刷新")
                    st.rerun()

        # ── Redis 缓存状态 ────────────────────────────────────────
        with st.expander("🗄️ Redis 缓存状态", expanded=False):
            stats = redis_cache_stats()
            if stats.get("connected"):
                st.success("Redis 已连接")
                st.caption(f"股票缓存 Key：{stats.get('stock_keys', 0)} 个  |  内存：{stats.get('used_memory', '?')}")
                if st.button("🗑️ 清空 Redis 缓存", key="flush_redis_btn", use_container_width=True):
                    n = redis_flush_all()
                    st.session_state["cache"] = {}
                    st.session_state["last_refresh"] = None
                    st.session_state.pop("_pending_syms", None)
                    st.success(f"已清除 {n} 个缓存键，下次刷新将重新抓取数据")
                    st.rerun()
            else:
                st.warning(f"Redis 未连接：{stats.get('error', '未知错误')}")

        # ── 板块龙头快速导入 ──────────────────────────────────────
        with st.expander("按板块筛选龙头股", expanded=False):
            try:
                from train_sector_leaders import SECTOR_LEADERS
                sector_names = list(SECTOR_LEADERS.keys())
                sel_sector = st.selectbox("选择板块", ["全部板块"] + sector_names,
                                          key="sidebar_sector_sel")
                if sel_sector == "全部板块":
                    preview_stocks = [(n, s) for items in SECTOR_LEADERS.values() for n, s in items]
                else:
                    preview_stocks = SECTOR_LEADERS.get(sel_sector, [])

                # 去重
                seen_s = set()
                preview_unique = []
                for n, s in preview_stocks:
                    if s not in seen_s:
                        seen_s.add(s)
                        preview_unique.append((n, s))

                st.caption(f"{len(preview_unique)} 只")
                for cn, sym in preview_unique[:8]:
                    st.markdown(
                        f'<div style="font-size:12px;padding:1px 4px;color:#ccc">'
                        f'<code>{sym}</code> {cn}</div>',
                        unsafe_allow_html=True
                    )
                if len(preview_unique) > 8:
                    st.caption(f"…共 {len(preview_unique)} 只")

                col_add, col_replace = st.columns(2)
                syms_to_add = [s for _, s in preview_unique]
                with col_add:
                    if st.button("追加到监控", use_container_width=True, key="sidebar_add_sector"):
                        merged = list(dict.fromkeys(st.session_state["stocks"] + syms_to_add))
                        st.session_state["stocks"] = merged
                        save_stock_list(merged)
                        _fetch_stock.clear()
                        st.success(f"已追加，共 {len(merged)} 只")
                        st.rerun()
                with col_replace:
                    if st.button("替换监控池", use_container_width=True, key="sidebar_replace_sector"):
                        st.session_state["stocks"] = syms_to_add
                        save_stock_list(syms_to_add)
                        _fetch_stock.clear()
                        st.success(f"已替换为 {len(syms_to_add)} 只")
                        st.rerun()
            except Exception:
                st.caption("板块数据加载失败")

        st.divider()

        # ── 参数设置 ───────────────────────────────────────────────
        st.subheader("参数设置")

        interval_label = st.selectbox(
            "K线周期",
            ["日线", "60分钟", "30分钟"],
            index=["日线", "60分钟", "30分钟"].index(st.session_state.get("interval_label", "日线")),
        )
        if interval_label != st.session_state.get("interval_label"):
            st.session_state["interval_label"] = interval_label
            _fetch_stock.clear()

        refresh_min = st.slider("自动刷新间隔（分钟）", 1, 30,
                                 st.session_state["params"]["refresh_interval"])
        st.session_state["params"]["refresh_interval"] = refresh_min

        with st.expander("策略参数调整"):
            p = st.session_state["params"]

            p["pullback_min"] = st.slider(
                "健康回调最小幅度", 0.02, 0.10,
                float(p["pullback_min"]), 0.01, format="%.0f%%",
                help="上升趋势中等待回调入场的最小幅度"
            )
            p["pullback_max"] = st.slider(
                "健康回调最大幅度", 0.05, 0.20,
                float(p["pullback_max"]), 0.01, format="%.0f%%"
            )
            p["volume_amplify"] = st.slider(
                "量能放大阈值（倍）", 1.0, 3.0,
                float(p["volume_amplify"]), 0.1
            )
            p["breakout_pullback"] = st.slider(
                "突破回踩阈值", 0.10, 0.50,
                float(p["breakout_pullback"]), 0.05, format="%.0f%%"
            )
            p["stop_loss_pct"] = st.slider(
                "止损比例", 0.03, 0.15,
                float(p["stop_loss_pct"]), 0.01, format="%.0f%%"
            )
            p["take_profit_pct"] = st.slider(
                "止盈比例", 0.05, 0.30,
                float(p["take_profit_pct"]), 0.01, format="%.0f%%"
            )

            if st.button("恢复默认参数"):
                from config import DEFAULT_PARAMS
                st.session_state["params"] = dict(DEFAULT_PARAMS)
                st.rerun()

        st.divider()

        # ── 价格预警设置 ───────────────────────────────────────────
        st.subheader("价格预警")
        alert_sym = st.selectbox("选择股票", st.session_state["stocks"],
                                  key="alert_sym_select")
        cur_cfg = st.session_state["alert_prices"].get(alert_sym, {})

        col1, col2 = st.columns(2)
        with col1:
            high_lim = st.number_input("价格上限", min_value=0.0,
                                        value=float(cur_cfg.get("high") or 0),
                                        format="%.2f", key="alert_high")
        with col2:
            low_lim = st.number_input("价格下限", min_value=0.0,
                                       value=float(cur_cfg.get("low") or 0),
                                       format="%.2f", key="alert_low")

        if st.button("设置预警", use_container_width=True):
            st.session_state["alert_prices"][alert_sym] = {
                "high": high_lim if high_lim > 0 else None,
                "low":  low_lim  if low_lim  > 0 else None,
            }
            st.success("预警已设置")

        st.divider()

        # ── 政策重点股票快速导入 ────────────────────────────────────
        st.subheader("政策重点研究池")
        key_syms  = get_key_research_symbols()
        risk_syms = get_risk_symbols()
        st.caption(f"利好股票 {len(key_syms)} 只 | 利空风险 {len(risk_syms)} 只")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("导入利好股票", use_container_width=True, key="import_policy_bull"):
                merged = list(dict.fromkeys(st.session_state["stocks"] + key_syms))
                st.session_state["stocks"] = merged
                save_stock_list(merged)
                _fetch_stock.clear()
                st.success(f"已导入，监控池共 {len(merged)} 只")
                st.rerun()
        with col_b:
            if st.button("仅看利好股票", use_container_width=True, key="view_policy_bull"):
                st.session_state["stocks"] = key_syms
                save_stock_list(key_syms)
                _fetch_stock.clear()
                st.info("已切换至政策利好股票列表")
                st.rerun()

        st.divider()

        # ── 最近预警记录 ───────────────────────────────────────────
        alerts = load_alerts()
        if alerts:
            st.subheader("最近预警")
            for a in reversed(alerts[-5:]):
                st.warning(f"[{a.get('timestamp','')[:16]}] {a.get('message','')}")

        st.divider()

        # ── 自选监控列表 ───────────────────────────────────────────
        watchlist = st.session_state.get("watchlist", set())
        st.subheader(f"⭐ 自选股 ({len(watchlist)} 只)")
        if watchlist:
            name_map_sb = load_stock_names()
            cache_sb    = st.session_state.get("cache", {})
            for wl_sym in sorted(watchlist):
                cn  = name_map_sb.get(wl_sym, wl_sym)
                ml_ = (cache_sb.get(wl_sym) or {}).get("ml") or {}
                ndp = ml_.get("next_day_up_prob")
                ndp_txt = f"  明日{ndp:.0f}%" if ndp is not None else ""
                col_w1, col_w2 = st.columns([3, 1])
                with col_w1:
                    st.markdown(
                        f'<div style="font-size:12px;color:#e0e0e0;padding:2px 0">'
                        f'<code>{wl_sym}</code> {cn}{ndp_txt}</div>',
                        unsafe_allow_html=True,
                    )
                with col_w2:
                    if st.button("✕", key=f"wl_rm_{wl_sym}", help=f"移除 {wl_sym}"):
                        watchlist.discard(wl_sym)
                        st.session_state["watchlist"] = watchlist
                        save_watchlist(watchlist)
                        st.rerun()
            if st.button("清空自选", key="wl_clear_all", use_container_width=True):
                st.session_state["watchlist"] = set()
                save_watchlist(set())
                st.rerun()
        else:
            st.caption("在各股票列表中点击 ⭐ 加入自选")

        st.divider()

        # ── 数据库状态 ─────────────────────────────────────────────
        with st.expander("📦 数据库状态"):
            try:
                stats = _db.get_db_stats()
                for tbl, cnt in stats.items():
                    st.caption(f"{tbl}: {cnt} 行")
            except Exception as _e:
                st.caption(f"DB 未连接: {_e}")

        st.caption(f"最后刷新：{st.session_state.get('last_refresh', '—') or '—'}")
        st.caption("© 2025 A股量化监控工具")


# ══════════════════════════════════════════════════════════════════
# 图表工具函数
# ══════════════════════════════════════════════════════════════════

def _dark_layout(fig: go.Figure, title: str = "", height: int = 500) -> go.Figure:
    """统一深色主题图表样式"""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#eee")),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#ccc"),
        height=height,
        margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=dict(gridcolor="#2d3147", zerolinecolor="#2d3147"),
        yaxis=dict(gridcolor="#2d3147", zerolinecolor="#2d3147"),
    )
    return fig


def build_kline_chart(df: pd.DataFrame, symbol: str, title: str = "") -> go.Figure:
    """构建带均线、BOLL、MACD、成交量的综合K线图"""
    if df.empty:
        return go.Figure()

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.20, 0.25],
        vertical_spacing=0.03,
        subplot_titles=("K线 + 均线 + 布林带", "成交量", "MACD"),
    )

    # ── K线 ───────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        increasing_line_color="#FF4B4B",
        decreasing_line_color="#26A69A",
        name="K线", showlegend=False,
    ), row=1, col=1)

    # 均线
    ma_cfg = [("ma5","#FFD700"),("ma20","#1E90FF"),("ma60","#FF69B4"),("ma120","#98FB98")]
    for col, color in ma_cfg:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], mode="lines",
                line=dict(color=color, width=1.2),
                name=col.upper(), opacity=0.9,
            ), row=1, col=1)

    # 布林带
    if "boll_upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["boll_upper"], mode="lines",
            line=dict(color="#888", width=1, dash="dot"),
            name="BOLL上轨", showlegend=True,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["boll_lower"], mode="lines",
            line=dict(color="#888", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(128,128,128,0.07)",
            name="BOLL下轨",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["boll_mid"], mode="lines",
            line=dict(color="#aaa", width=0.8, dash="dash"),
            name="BOLL中轨", showlegend=False,
        ), row=1, col=1)

    # ── 成交量 ────────────────────────────────────────────────────
    colors_vol = ["#FF4B4B" if c >= o else "#26A69A"
                  for c, o in zip(df["close"], df["open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["volume"],
        marker_color=colors_vol, name="成交量", showlegend=False,
    ), row=2, col=1)
    if "vol_ma5" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["vol_ma5"],
            line=dict(color="#FFD700", width=1),
            name="5日均量", showlegend=False,
        ), row=2, col=1)

    # ── MACD ──────────────────────────────────────────────────────
    if "macd" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["macd"],
            line=dict(color="#1E90FF", width=1.2),
            name="DIF", showlegend=True,
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["macd_signal"],
            line=dict(color="#FF69B4", width=1.2),
            name="DEA",
        ), row=3, col=1)
        macd_colors = ["#FF4B4B" if v >= 0 else "#26A69A"
                       for v in df["macd_hist"].fillna(0)]
        fig.add_trace(go.Bar(
            x=df.index, y=df["macd_hist"],
            marker_color=macd_colors, name="MACD柱", showlegend=True,
        ), row=3, col=1)

    fig = _dark_layout(fig, title or symbol, height=650)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def build_indicator_radar(latest_data: dict, symbol: str) -> go.Figure:
    """构建综合指标雷达图"""
    def norm(v, lo, hi):
        v = float(v) if v is not None else (lo + hi) / 2
        return max(0, min(100, (v - lo) / (hi - lo) * 100))

    categories = ["趋势强度", "动量", "超买超卖", "量能", "波动"]
    values = [
        norm(latest_data.get("score", 5), 0, 10),
        norm(latest_data.get("macd", 0), -0.5, 0.5),
        norm(100 - abs(latest_data.get("rsi14", 50) - 50) * 2, 0, 100),
        norm(latest_data.get("vol_ratio", 1), 0, 3),
        norm(100 - latest_data.get("boll_width", 0.1) * 500, 0, 100),
    ]

    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself", fillcolor="rgba(51,181,229,0.2)",
        line=dict(color="#33B5E5", width=2),
        name=symbol,
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#1e2130",
            radialaxis=dict(visible=True, range=[0, 100], color="#888"),
            angularaxis=dict(color="#ccc"),
        ),
        paper_bgcolor="#0e1117",
        font=dict(color="#ccc"),
        height=300,
        margin=dict(l=40, r=40, t=40, b=40),
        showlegend=False,
    )
    return fig


# ══════════════════════════════════════════════════════════════════
# 页面：监控总览
# ══════════════════════════════════════════════════════════════════

def page_overview():
    st.markdown("## 监控总览")

    cache      = st.session_state.get("cache", {})
    name_map   = load_stock_names()
    all_stocks = st.session_state.get("stocks", [])

    # 尚未加载数据的股票（只在名单中但 cache 为空）
    missing = [s for s in all_stocks if s not in cache or cache[s].get("df", pd.DataFrame()).empty]

    if not cache:
        st.info("正在加载数据，请稍候…（首次加载 180 只股票约需 1-2 分钟）")
        return

    col_filter, col_sector, col_search = st.columns([2, 2, 2])
    with col_filter:
        filter_sig = st.selectbox(
            "信号筛选",
            ["全部", "买入", "卖出", "观望", "持有", "止损"],
            key="overview_filter",
        )
    with col_sector:
        try:
            from train_sector_leaders import SECTOR_LEADERS
            sector_opts = ["全部板块"] + list(SECTOR_LEADERS.keys())
            sector_syms = {s for items in SECTOR_LEADERS.values() for _, s in items}
        except Exception:
            sector_opts = ["全部板块"]
            sector_syms = set()
        filter_sector = st.selectbox("板块筛选", sector_opts, key="overview_sector")
        if filter_sector != "全部板块":
            sector_syms = {s for _, s in SECTOR_LEADERS.get(filter_sector, [])}
    with col_search:
        search_kw = st.text_input("搜索（代码/中文名）", placeholder="如 600519 或 茅台", key="overview_search")

    sig_map_rev = {"买入": "BUY", "卖出": "SELL", "观望": "WATCH",
                   "持有": "HOLD", "止损": "STOP_LOSS"}

    rows = []
    for sym, data in cache.items():
        if not data or data.get("df") is None or data["df"].empty:
            continue
        # 板块过滤
        if filter_sector != "全部板块" and sym not in sector_syms:
            continue

        df  = data["df"]
        sig = data.get("signal", {}) or {}
        sig_type = sig.get("signal", "WATCH")

        if filter_sig != "全部" and sig_type != sig_map_rev.get(filter_sig, ""):
            continue

        cn_name = (name_map.get(sym)
                   or data.get("info", {}).get("cn_name", "")
                   or data.get("info", {}).get("name", "")
                   or sym)

        # 关键词搜索
        if search_kw and search_kw.lower() not in sym.lower() and search_kw not in cn_name:
            continue

        ml  = data.get("ml") or {}
        ml3 = ml.get("3d", {})
        latest = df.iloc[-1]

        prev_close = float(df["close"].iloc[-2]) if len(df) > 1 else float(latest["close"])
        chg_pct    = (float(latest["close"]) - prev_close) / prev_close * 100 if prev_close else 0

        up_prob       = ml3.get("probabilities", {}).get("上涨", 0.0)
        next_day_prob = ml.get("next_day_up_prob")
        rows.append({
            "股票代码":      sym,
            "中文名称":      cn_name[:6],
            "当前价格":      round(float(latest["close"]), 2),
            "涨跌幅%":       round(chg_pct, 2),
            "行情类型":      market_type_text(data.get("market_type", "")),
            "交易信号":      signal_text(sig_type),
            "AI预测(3日)":  ml3.get("prediction", "—"),
            "上涨概率%":     round(float(up_prob), 1),
            "明日涨超2%%":   round(float(next_day_prob), 1) if next_day_prob is not None else None,
            "可信度":        ml3.get("confidence", "—"),
            "强度评分":      round(float(data.get("score", 0)), 2),
            "仓位建议":      data.get("position", {}).get("position", "—"),
            "_signal":       sig_type,
            "_score":        data.get("score", 0),
        })

    # 未加载数据的股票提示
    not_loaded = [s for s in all_stocks if s not in cache or cache[s].get("df", pd.DataFrame()).empty]
    if not_loaded:
        st.info(f"⏳ 还有 {len(not_loaded)} 只股票数据待加载（后台并发获取中…）")

    if not rows:
        st.warning("暂无符合条件的股票数据，请等待后台数据加载完成")
        return

    # 顶部汇总卡片
    buys      = sum(1 for r in rows if r["_signal"] == "BUY")
    sells     = sum(1 for r in rows if r["_signal"] == "SELL")
    stops     = sum(1 for r in rows if r["_signal"] == "STOP_LOSS")
    avg_score = np.mean([r["_score"] for r in rows])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("已加载",    f"{len(rows)} 只")
    c2.metric("买入信号",  f"{buys} 只",  delta="关注" if buys > 0 else None)
    c3.metric("卖出信号",  f"{sells} 只", delta="警惕" if sells > 0 else None, delta_color="inverse")
    c4.metric("止损信号",  f"{stops} 只", delta_color="inverse")
    c5.metric("平均强度",  f"{avg_score:.1f}/10")

    st.divider()

    # 排序（默认排序，表格内可点列头二次排序）
    sort_col = st.radio("默认排序", ["强度评分↓", "涨跌幅↓", "信号优先"],
                        horizontal=True, key="overview_sort")
    if sort_col == "强度评分↓":
        rows = sorted(rows, key=lambda r: r["_score"], reverse=True)
    elif sort_col == "涨跌幅↓":
        rows = sorted(rows, key=lambda r: r["涨跌幅%"], reverse=True)
    else:
        sig_order = {"BUY": 0, "STOP_LOSS": 1, "SELL": 2, "HOLD": 3, "WATCH": 4}
        rows = sorted(rows, key=lambda r: sig_order.get(r["_signal"], 9))

    # 详细表格（分页）
    PAGE_SIZE = 50
    total_pages = max(1, (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = st.number_input("页码", min_value=1, max_value=total_pages, value=1,
                            key="overview_page") if total_pages > 1 else 1
    page_rows = rows[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
    if total_pages > 1:
        st.caption(f"第 {page}/{total_pages} 页，每页 {PAGE_SIZE} 只，共 {len(rows)} 只（点击列头可排序）")

    watchlist_ov = st.session_state.get("watchlist", set())
    display_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                                for r in page_rows])
    display_df.insert(0, "⭐", display_df["股票代码"].isin(watchlist_ov))

    edited_ov = st.data_editor(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=min(len(page_rows) * 35 + 60, 620),
        column_config={
            "⭐":           st.column_config.CheckboxColumn("⭐", help="加入/移出自选", width="small"),
            "当前价格":    st.column_config.NumberColumn("当前价格", format="¥%.2f"),
            "涨跌幅%":     st.column_config.NumberColumn("涨跌幅%",  format="%.2f%%"),
            "上涨概率%":   st.column_config.NumberColumn("上涨概率%", format="%.1f%%"),
            "明日涨超2%%": st.column_config.NumberColumn("明日涨超2%", format="%.1f%%"),
            "强度评分":    st.column_config.NumberColumn("强度评分", format="%.1f"),
        },
        disabled=[c for c in display_df.columns if c != "⭐"],
    )
    # 同步 watchlist：保留本页以外的条目，用本页编辑结果覆盖本页条目
    page_syms   = set(display_df["股票代码"].tolist())
    new_checked = set(edited_ov[edited_ov["⭐"]]["股票代码"].tolist())
    updated_wl  = (watchlist_ov - page_syms) | new_checked
    if updated_wl != watchlist_ov:
        st.session_state["watchlist"] = updated_wl
        save_watchlist(updated_wl)
        st.rerun()

    # 买入信号快速跳转卡片
    buy_rows = [r for r in rows if r["_signal"] == "BUY"]
    if buy_rows:
        st.divider()
        st.subheader(f"🟢 买入信号 ({len(buy_rows)} 只)")
        cols = st.columns(min(len(buy_rows), 5))
        for i, row in enumerate(buy_rows[:10]):
            sym = row["股票代码"]
            with cols[i % 5]:
                if st.button(
                    f"**{row['中文名称']}**\n¥{row['当前价格']}\n{row['涨跌幅%']:+.2f}%",
                    key=f"quick_{sym}",
                    use_container_width=True,
                ):
                    st.session_state["selected_stock"] = sym


# ══════════════════════════════════════════════════════════════════
# 页面：个股详情
# ══════════════════════════════════════════════════════════════════

def page_stock_detail():
    st.markdown("## 个股详情")

    cache     = st.session_state.get("cache", {})
    stocks    = st.session_state["stocks"]
    name_map  = load_stock_names()
    if not stocks:
        st.warning("请先在侧边栏添加股票")
        return

    default_idx = 0
    if st.session_state.get("selected_stock") in stocks:
        default_idx = stocks.index(st.session_state["selected_stock"])

    def _sym_label(s):
        cn = name_map.get(s, "")
        return f"{s}  {cn}" if cn else s

    sym = st.selectbox("选择股票", stocks, index=default_idx,
                        format_func=_sym_label, key="detail_sym_select")
    st.session_state["selected_stock"] = sym

    data = cache.get(sym)
    if not data or data.get("df") is None or data["df"].empty:
        st.warning(f"[{sym}] 数据尚未加载，请点击侧边栏「立即刷新」")
        return

    df      = data["df"]
    info    = data.get("info", {})
    sig     = data.get("signal", {}) or {}
    mtype   = data.get("market_type", "OSCILLATION")
    score   = data.get("score", 0)
    pos     = data.get("position", {}) or {}
    stop    = data.get("stop", {}) or {}
    ml      = data.get("ml", {}) or {}

    latest     = df.iloc[-1]
    prev_close = float(df["close"].iloc[-2]) if len(df) > 1 else float(latest["close"])
    chg_pct    = (float(latest["close"]) - prev_close) / prev_close * 100

    # ── 顶部信息栏 ────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns([2, 1.5, 1.5, 1.5, 2])
    with c1:
        st.markdown(f"### {info.get('name', sym)}")
        st.caption(f"{sym} | {info.get('sector','—')} · {info.get('industry','—')}")
    with c2:
        st.metric("当前价格", fmt_price(float(latest["close"])),
                  delta=fmt_pct(chg_pct))
    with c3:
        sig_type = sig.get("signal", "WATCH")
        color = signal_color(sig_type)
        badge = signal_text(sig_type)
        st.markdown(f"**交易信号**")
        st.markdown(f'<span class="sig-badge sig-{sig_type.lower().replace("_","-")}" '
                    f'style="background:{color}">{badge}</span>',
                    unsafe_allow_html=True)
    with c4:
        mt_text  = market_type_text(mtype)
        mt_emoji = market_type_emoji(mtype)
        st.markdown(f"**行情类型**")
        st.markdown(f"{mt_emoji} {mt_text}")
    with c5:
        st.markdown(f"**强度评分**")
        score_pct = score * 10
        color_bar = "#00C851" if score >= 6 else ("#FFBB33" if score >= 4 else "#FF4444")
        st.markdown(
            f'<div class="score-bar-bg"><div class="score-bar-fill" '
            f'style="width:{score_pct}%;background:{color_bar}"></div></div>'
            f'<small>{score}/10 分</small>',
            unsafe_allow_html=True
        )

    st.divider()

    # ── K线图 ─────────────────────────────────────────────────────
    fig = build_kline_chart(df, sym, f"{info.get('name', sym)} ({sym})")
    st.plotly_chart(fig, use_container_width=True, key="pc_1")

    # ── 详细指标 + 信号解读 ───────────────────────────────────────
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.subheader("近10日技术指标")
        recent = df.tail(10).copy()
        cols_show = [c for c in ["close", "ma20", "ma60", "rsi14", "cci",
                                  "kdj_k", "macd", "vol_ratio", "boll_pct_b"]
                     if c in recent.columns]
        recent_disp = recent[cols_show].round(2)
        recent_disp.index = recent_disp.index.strftime("%m-%d")
        st.dataframe(recent_disp, use_container_width=True)

        # 导出按钮
        csv_data = export_csv(df[cols_show].round(4))
        st.download_button(
            "导出指标数据(CSV)", csv_data,
            file_name=f"{sym}_indicators.csv",
            mime="text/csv", key=f"dl_csv_{sym}",
        )

    with col_r:
        st.subheader("策略信号解读")
        sig_type = sig.get("signal", "WATCH")
        color    = signal_color(sig_type)
        st.markdown(
            f'<div class="metric-card {sig_type.lower().replace("_","-")}">'
            f'<b style="color:{color}">【{signal_text(sig_type)}】{sig.get("strategy","")}</b><br/>'
            f'<small>{sig.get("reason", "")}</small></div>',
            unsafe_allow_html=True
        )

        st.markdown(f"**可信度：** {sig.get('confidence','—')}")
        st.markdown(f"**仓位建议：** {pos.get('advice','—')}")

        if stop:
            st.subheader("止损止盈参考")
            s1, s2 = st.columns(2)
            s1.metric("止损价", f"¥{stop.get('stop_loss','—')}",
                       delta=f"-{stop.get('stop_loss_pct','?')}%", delta_color="inverse")
            s2.metric("止盈价", f"¥{stop.get('take_profit','—')}",
                       delta=f"+{stop.get('take_profit_pct','?')}%")
            st.caption(f"风险收益比: {stop.get('risk_reward','—')} | {stop.get('stop_reason','')}")

        st.divider()

        # 支撑压力位
        sr = get_support_resistance(df)
        st.subheader("支撑/压力位")
        sr_data = {
            "20日压力":  fmt_price(sr.get("resistance_20d")),
            "60日压力":  fmt_price(sr.get("resistance_60d")),
            "20日支撑":  fmt_price(sr.get("support_20d")),
            "60日支撑":  fmt_price(sr.get("support_60d")),
            "MA20":     fmt_price(sr.get("ma20")),
            "MA60":     fmt_price(sr.get("ma60")),
        }
        for k, v in sr_data.items():
            st.markdown(f"- **{k}:** {v}")

    # ── 雷达图 ────────────────────────────────────────────────────
    st.divider()
    st.subheader("综合指标雷达")
    latest_dict = {**{k: (float(v) if not pd.isna(v) else None)
                      for k, v in latest.items()},
                   "score": score}
    radar_fig = build_indicator_radar(latest_dict, sym)
    st.plotly_chart(radar_fig, use_container_width=True, key="pc_2")

    # ── 风险提示 ──────────────────────────────────────────────────
    st.info("⚠️ 以上分析基于历史数据和量化模型，不构成投资建议。股市有风险，投资需谨慎。")


# ══════════════════════════════════════════════════════════════════
# 页面：全球市场
# ══════════════════════════════════════════════════════════════════

def page_global_market():
    st.markdown("## 全球市场")

    gdata = st.session_state.get("global_data", {})

    if not gdata:
        st.info("全球市场数据加载中...")
        return

    # ── 指数卡片 ──────────────────────────────────────────────────
    st.subheader("主要指数实时行情")
    cols = st.columns(len(gdata))
    for i, (name, d) in enumerate(gdata.items()):
        with cols[i]:
            price = d.get("price")
            chg   = d.get("change_pct")
            if price is None:
                st.metric(name, "N/A", "数据异常")
            else:
                color_emoji = "🔴" if chg and chg < 0 else "🟢"
                st.metric(
                    f"{color_emoji} {name}",
                    fmt_price(price, 1 if price > 1000 else 2),
                    delta=fmt_pct(chg) if chg is not None else "—",
                )

    st.divider()

    # ── 联动分析 ──────────────────────────────────────────────────
    st.subheader("A股联动分析")
    linkage = get_global_linkage_text(gdata)
    st.markdown(f"> {linkage}")

    # ── 涨跌幅对比柱状图 ─────────────────────────────────────────
    valid = {k: v for k, v in gdata.items()
             if v.get("change_pct") is not None}

    if valid:
        names  = list(valid.keys())
        chgs   = [valid[n]["change_pct"] for n in names]
        colors = ["#FF4B4B" if c >= 0 else "#26A69A" for c in chgs]

        fig = go.Figure(go.Bar(
            x=names, y=chgs,
            marker_color=colors,
            text=[fmt_pct(c) for c in chgs],
            textposition="outside",
        ))
        fig = _dark_layout(fig, "全球主要指数涨跌幅（%）", height=380)
        fig.add_hline(y=0, line_color="#888", line_width=1)
        st.plotly_chart(fig, use_container_width=True, key=f"pc_3_{i}")

    # ── 详细数据表 ────────────────────────────────────────────────
    st.subheader("详细数据")
    rows = []
    for name, d in gdata.items():
        rows.append({
            "指数":    name,
            "代码":    d.get("symbol",""),
            "最新价":  d.get("price"),
            "涨跌幅%": d.get("change_pct"),
            "开盘":    d.get("open"),
            "最高":    d.get("high"),
            "最低":    d.get("low"),
        })
    st.dataframe(
        pd.DataFrame(rows), use_container_width=True, hide_index=True,
        column_config={
            "最新价":  st.column_config.NumberColumn("最新价",  format="%.2f"),
            "涨跌幅%": st.column_config.NumberColumn("涨跌幅%", format="%.2f%%"),
            "开盘":    st.column_config.NumberColumn("开盘",    format="%.2f"),
            "最高":    st.column_config.NumberColumn("最高",    format="%.2f"),
            "最低":    st.column_config.NumberColumn("最低",    format="%.2f"),
        },
    )

    # ── A股联动建议 ───────────────────────────────────────────────
    st.divider()
    st.subheader("操作建议")
    us_chgs = [v["change_pct"] for k, v in valid.items()
               if k in ("标普500","纳斯达克","道琼斯") and v.get("change_pct") is not None]
    avg_us  = np.mean(us_chgs) if us_chgs else 0

    if avg_us > 1.5:
        st.success("美股大涨，A股开盘情绪偏乐观，可适当关注科技、消费龙头。注意高开低走风险。")
    elif avg_us < -1.5:
        st.error("美股大跌，A股开盘面临外部压力，建议控制仓位，谨慎操作，优先观望。")
    elif avg_us > 0.5:
        st.info("美股偏强，A股短期有一定支撑，可正常按策略操作。")
    elif avg_us < -0.5:
        st.warning("美股偏弱，A股存在一定压制，注意板块分化，避免追高。")
    else:
        st.info("全球市场运行平稳，A股走势以自身基本面和政策为主导。")


# ══════════════════════════════════════════════════════════════════
# 页面：AI 预测
# ══════════════════════════════════════════════════════════════════

def page_ai_prediction():
    st.markdown("## AI 量化预测")
    st.caption("⚠️ 量化预测基于历史数据和机器学习模型，不构成投资建议，仅供参考")

    cache = st.session_state.get("cache", {})
    if not cache:
        st.info("数据加载中...")
        return

    # ── 总览表 ────────────────────────────────────────────────────
    st.subheader("所有股票预测摘要")
    rows = []
    for sym, data in cache.items():
        if not data or data.get("df") is None or data["df"].empty:
            continue
        ml   = data.get("ml") or {}
        ml3  = ml.get("3d", {})
        ml5  = ml.get("5d", {})
        info = data.get("info", {})

        ndp = ml.get("next_day_up_prob")
        rows.append({
            "股票":         f"{info.get('name',sym)[:6]}({sym})",
            "明日涨超2%%":  round(float(ndp), 1) if ndp is not None else None,
            "3日预测":      ml3.get("prediction", "—"),
            "上涨概率(3d)%": round(float(ml3.get("probabilities", {}).get("上涨", 0)), 1),
            "3日可信度":    ml3.get("confidence", "—"),
            "5日预测":      ml5.get("prediction", "—"),
            "上涨概率(5d)%": round(float(ml5.get("probabilities", {}).get("上涨", 0)), 1),
            "5日可信度":    ml5.get("confidence", "—"),
            "3日OOS准确率%": ml.get("acc_1m"),
            "5日OOS准确率%": ml.get("acc_3m"),
            "1日AUC":       ml.get("acc_1d"),
            "训练时间":     ml.get("last_trained", "—"),
        })

    if rows:
        watchlist_ai = st.session_state.get("watchlist", set())
        ai_df = pd.DataFrame(rows)
        # 提取纯代码（格式"名称(代码)"）用于判断自选状态
        ai_df["_sym"] = ai_df["股票"].str.extract(r'\(([^)]+)\)$')[0].fillna(ai_df["股票"])
        ai_df.insert(0, "⭐", ai_df["_sym"].isin(watchlist_ai))

        edited_ai = st.data_editor(
            ai_df.drop(columns=["_sym"]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "⭐":            st.column_config.CheckboxColumn("⭐", help="加入/移出自选", width="small"),
                "明日涨超2%%":   st.column_config.NumberColumn("明日涨超2%", format="%.1f%%"),
                "上涨概率(3d)%": st.column_config.NumberColumn("上涨概率(3d)", format="%.1f%%"),
                "上涨概率(5d)%": st.column_config.NumberColumn("上涨概率(5d)", format="%.1f%%"),
                "3日OOS准确率%": st.column_config.NumberColumn("3日OOS准确率", format="%.1f%%"),
                "5日OOS准确率%": st.column_config.NumberColumn("5日OOS准确率", format="%.1f%%"),
                "1日AUC":        st.column_config.NumberColumn("1日AUC", format="%.4f"),
            },
            disabled=[c for c in ai_df.drop(columns=["_sym"]).columns if c != "⭐"],
        )
        # 同步 watchlist（使用辅助列 _sym 识别代码）
        edited_ai["_sym"] = ai_df["_sym"].values
        ai_page_syms  = set(ai_df["_sym"].tolist())
        ai_checked    = set(edited_ai[edited_ai["⭐"]]["_sym"].tolist())
        updated_wl_ai = (watchlist_ai - ai_page_syms) | ai_checked
        if updated_wl_ai != watchlist_ai:
            st.session_state["watchlist"] = updated_wl_ai
            save_watchlist(updated_wl_ai)
            st.rerun()

    st.divider()

    # ── 单股详细预测 ──────────────────────────────────────────────
    st.subheader("个股详细预测")
    stocks = [s for s in st.session_state["stocks"] if s in cache and not cache[s]["df"].empty]
    if not stocks:
        return

    sym  = st.selectbox("选择股票", stocks, key="ai_sym_select")
    data = cache.get(sym, {})
    df   = data.get("df", pd.DataFrame())
    ml   = data.get("ml") or {}

    # 重新训练按钮
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("重新训练模型", key=f"retrain_{sym}"):
            with st.spinner(f"正在训练 {sym} 模型..."):
                if sym not in st.session_state["ml_models"]:
                    st.session_state["ml_models"][sym] = QuantMLModel(sym)
                model      = st.session_state["ml_models"][sym]
                gdata      = st.session_state.get("global_data", {})
                macro_data = _build_macro_data(sym, gdata)
                result = model.train(df, macro_data=macro_data)
                if result.get("success"):
                    st.success(f"训练完成！样本:{result['samples']}，近1月准确率:{result.get('acc_1m','—')}%")
                    ml = model.predict(df, macro_data=macro_data)
                    if sym in cache:
                        cache[sym]["ml"] = ml
                    st.rerun()
                else:
                    st.error(f"训练失败：{result.get('message','')}")

    if not ml:
        st.info("模型尚未训练，请点击「重新训练模型」")
        return

    # ── 1日二分类卡片 ─────────────────────────────────────────────
    ndp = ml.get("next_day_up_prob")
    if ndp is not None:
        auc = ml.get("acc_1d")
        color_1d = "#00C851" if ndp >= 60 else ("#FFBB33" if ndp >= 40 else "#FF4444")
        st.markdown(
            f'<div class="metric-card" style="border-left-color:{color_1d}">'
            f'<b style="font-size:14px;color:#aaa">明日涨超2%概率</b>&nbsp;&nbsp;'
            f'<b style="color:{color_1d};font-size:28px">{ndp:.1f}%</b>'
            + (f'&nbsp;<span style="color:#888;font-size:12px">OOS AUC: {auc:.4f}</span>' if auc else "")
            + f'</div>',
            unsafe_allow_html=True
        )

    # ── 3日/5日预测卡片 ───────────────────────────────────────────
    col3, col5 = st.columns(2)

    for col, key, label in [(col3, "3d", "3日"), (col5, "5d", "5日")]:
        pred = ml.get(key, {})
        with col:
            st.markdown(f"**未来{label}预测**")
            main   = pred.get("prediction", "—")
            conf   = pred.get("confidence", "—")
            probas = pred.get("probabilities", {})

            color_map = {"上涨": "#00C851", "下跌": "#FF4444", "震荡": "#FFBB33"}
            color = color_map.get(main, "#aaa")
            st.markdown(
                f'<div class="metric-card" style="border-left-color:{color}">'
                f'<b style="color:{color};font-size:20px">{main}</b> '
                f'<span style="color:#aaa;font-size:13px">可信度：{conf}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

            # 概率条形图
            if probas:
                prob_df = pd.DataFrame(
                    {"类别": list(probas.keys()), "概率": list(probas.values())}
                )
                fig = px.bar(
                    prob_df, x="类别", y="概率",
                    color="类别",
                    color_discrete_map={"上涨": "#00C851", "震荡": "#FFBB33", "下跌": "#FF4444"},
                    title=f"未来{label}概率分布",
                    text_auto=True,
                )
                fig = _dark_layout(fig, height=280)
                fig.update_yaxes(range=[0, 100])
                st.plotly_chart(fig, use_container_width=True, key=f"pc_4_{label}")

    # ── 特征重要性 ────────────────────────────────────────────────
    imp = ml.get("feature_importance", {})
    if imp:
        st.subheader("TOP10 关键特征（影响预测的因素）")
        imp_df = pd.DataFrame(
            {"特征": list(imp.keys()), "重要性": list(imp.values())}
        ).sort_values("重要性", ascending=True)
        fig = px.bar(imp_df, x="重要性", y="特征", orientation="h",
                     title="特征重要性排行", color="重要性",
                     color_continuous_scale="blues")
        fig = _dark_layout(fig, height=350)
        st.plotly_chart(fig, use_container_width=True, key="pc_5")

    # ── 准确率信息 ────────────────────────────────────────────────
    acc1m = ml.get("acc_1m")
    acc3m = ml.get("acc_3m")
    acc1d = ml.get("acc_1d")
    if acc1m or acc3m or acc1d:
        st.subheader("OOS 评估指标（样本外测试集）")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("3日预测准确率", f"{acc1m}%" if acc1m else "—")
        a2.metric("5日预测准确率", f"{acc3m}%" if acc3m else "—")
        a3.metric("明日涨超2% AUC", f"{acc1d:.4f}" if acc1d else "—")
        a4.metric("最后训练时间", ml.get("last_trained", "—"))

    st.caption(ml.get("disclaimer", ""))


# ══════════════════════════════════════════════════════════════════
# 页面：对冲套利
# ══════════════════════════════════════════════════════════════════

def page_hedge_arbitrage():
    st.markdown("## ⚖️ 对冲套利分析")
    st.caption("AB股价差套利 · 个股vs上证50强弱对冲 · 信号扫描 · 回测 · 日报")

    from modules.hedge_arbitrage import (
        AB_PAIRS, SSE50_SYMBOL,
        get_fx_rate, fetch_pair_data, fetch_index_data,
        calc_ab_spread, calc_relative_strength,
        gen_ab_signals, gen_strength_signals,
        backtest_ab, backtest_strength,
        get_current_ab_signals, get_current_strength_signals,
        generate_daily_report,
    )

    tab_scan, tab_ab, tab_strength, tab_report, tab_ai, tab_selflearn, tab_paper = st.tabs([
        "📡 信号扫描", "📊 AB股套利", "💪 强弱对冲", "📋 套利日报",
        "🧠 AI增强套利", "🧬 自学习系统", "📝 模拟交易",
    ])

    # ══════════════════════════════════════════════════════════════
    # Tab1：信号扫描
    # ══════════════════════════════════════════════════════════════
    with tab_scan:
        st.subheader("当日对冲开仓信号")
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            entry_z = st.slider("入场 Z-score 阈值", 1.0, 3.0, 1.5, 0.1, key="scan_entry_z")
        with col2:
            scan_period = st.selectbox("回溯周期", ["6mo", "1y", "2y"], index=1, key="scan_period")
        with col3:
            st.markdown("")
            scan_btn = st.button("🔍 开始扫描", type="primary", key="scan_btn", use_container_width=True)

        if not scan_btn:
            st.info("点击「开始扫描」检测当前满足阈值的对冲信号")
        else:
            cache    = st.session_state.get("cache", {})
            name_map = load_stock_names()
            loaded_syms = [s for s in st.session_state.get("stocks", [])
                           if s in cache and not cache[s].get("df", pd.DataFrame()).empty]

            c_ab, c_str = st.columns(2)

            with c_ab:
                st.markdown("#### AB股价差信号")
                with st.spinner("扫描AB股对…"):
                    ab_sigs = get_current_ab_signals(entry_z=entry_z, period=scan_period)
                if ab_sigs:
                    sig_df = pd.DataFrame(ab_sigs)
                    disp_cols = ["标的", "方向", "Z-score", "偏离%", "比价", "历史均值", "20日相关性", "A股价格", "B股价格"]
                    disp_cols = [c for c in disp_cols if c in sig_df.columns]
                    st.dataframe(
                        sig_df[disp_cols], use_container_width=True, hide_index=True,
                        column_config={
                            "Z-score":    st.column_config.NumberColumn("Z-score",    format="%.3f"),
                            "偏离%":      st.column_config.NumberColumn("偏离%",      format="%+.2f%%"),
                            "比价":       st.column_config.NumberColumn("比价",       format="%.4f"),
                            "历史均值":   st.column_config.NumberColumn("均值",       format="%.4f"),
                            "20日相关性": st.column_config.NumberColumn("相关性",     format="%.3f"),
                        },
                    )
                    for s in ab_sigs:
                        color = "#00C851" if "多A" in s["方向"] else "#FF4444"
                        st.markdown(
                            f'<div class="metric-card" style="border-left-color:{color}">'
                            f'<b>{s["标的"]}</b> &nbsp; <code>{s["方向"]}</code> &nbsp;'
                            f'Z={s["Z-score"]:.2f} &nbsp; 偏离{s["偏离%"]:+.1f}%'
                            f'<br><span style="color:#aaa;font-size:12px">'
                            f'{s["A股"]} A=¥{s["A股价格"]} &nbsp;|&nbsp; {s["B股"]} B={s["B股价格"]} ({s["汇率"]})</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.success(f"当前无 AB 股满足 |Z| ≥ {entry_z} 的套利机会")

            with c_str:
                st.markdown("#### 个股强弱对冲信号")
                if not loaded_syms:
                    st.info("请先加载股票数据")
                else:
                    with st.spinner(f"扫描 {len(loaded_syms)} 只股票…"):
                        str_sigs = get_current_strength_signals(
                            loaded_syms, name_map,
                            entry_z=entry_z, period=scan_period
                        )
                    if str_sigs:
                        str_df = pd.DataFrame(str_sigs)
                        disp_cols2 = ["标的", "代码", "方向", "Z-score", "20日收益差%", "个股20日%", "指数20日%", "20日相关性"]
                        disp_cols2 = [c for c in disp_cols2 if c in str_df.columns]
                        st.dataframe(
                            str_df[disp_cols2], use_container_width=True, hide_index=True,
                            column_config={
                                "Z-score":     st.column_config.NumberColumn("Z-score",  format="%.3f"),
                                "20日收益差%": st.column_config.NumberColumn("20日超额%", format="%+.2f%%"),
                                "个股20日%":   st.column_config.NumberColumn("个股20日%", format="%+.2f%%"),
                                "指数20日%":   st.column_config.NumberColumn("指数20日%", format="%+.2f%%"),
                                "20日相关性":  st.column_config.NumberColumn("相关性",    format="%.3f"),
                            },
                        )
                    else:
                        st.success(f"当前无个股满足 |Z| ≥ {entry_z} 的强弱对冲机会")

    # ══════════════════════════════════════════════════════════════
    # Tab2：AB股套利详情 + 回测
    # ══════════════════════════════════════════════════════════════
    with tab_ab:
        st.subheader("AB股价差套利")

        col1, col2, col3 = st.columns([3, 2, 2])
        with col1:
            pair_name = st.selectbox("选择 AB 股对", list(AB_PAIRS.keys()), key="ab_pair_sel")
        with col2:
            ab_period = st.selectbox("回测周期", ["1y", "2y", "3y", "5y"], index=1, key="ab_period")
        with col3:
            ab_window = st.slider("Z-score 窗口（日）", 20, 120, 60, 10, key="ab_window")

        col4, col5, col6 = st.columns(3)
        with col4:
            ab_entry_z = st.slider("入场阈值 Z", 0.5, 3.0, 1.5, 0.1, key="ab_entry_z")
        with col5:
            ab_exit_z  = st.slider("出场阈值 Z", 0.1, 1.5, 0.5, 0.1, key="ab_exit_z")
        with col6:
            ab_stop    = st.slider("止损 %", 1.0, 10.0, 5.0, 0.5, key="ab_stop")

        run_ab = st.button("▶ 运行AB套利回测", type="primary", key="run_ab_bt")
        if not run_ab:
            st.info("调整参数后点击「运行AB套利回测」")
        else:
            a_sym, b_sym, ccy = AB_PAIRS[pair_name]
            with st.spinner(f"加载 {pair_name} 数据…"):
                fx   = get_fx_rate(ccy)
                df_p = fetch_pair_data(a_sym, b_sym, ab_period)

            if df_p.empty:
                st.error("数据获取失败，请检查股票代码或网络连接")
            else:
                df_p = calc_ab_spread(df_p, fx, window=ab_window)
                df_p = gen_ab_signals(df_p, entry_z=ab_entry_z, exit_z=ab_exit_z)
                result = backtest_ab(df_p, stop_loss=ab_stop/100, take_profit=0.04)

                if not result.get("success"):
                    st.error(result.get("message", "回测失败"))
                else:
                    m = result["metrics"]
                    # 指标卡片
                    st.divider()
                    c1, c2, c3, c4, c5, c6 = st.columns(6)
                    c1.metric("年化收益",  f"{m['ann_return']:+.2f}%")
                    c2.metric("夏普比率",  f"{m['sharpe']:.3f}")
                    c3.metric("最大回撤",  f"{m['max_drawdown']:.2f}%")
                    c4.metric("胜率",      f"{m['win_rate']:.1f}%")
                    c5.metric("交易次数",  m['total_trades'])
                    c6.metric("盈利因子",  f"{m['profit_factor']:.3f}")

                    st.divider()
                    ch1, ch2 = st.columns([3, 2])

                    with ch1:
                        # 净值曲线
                        nav_fig = go.Figure()
                        nav_fig.add_trace(go.Scatter(
                            x=result["nav"].index, y=result["nav"].values,
                            name="对冲净值", line=dict(color="#33B5E5", width=2), fill="tozeroy",
                            fillcolor="rgba(51,181,229,0.08)",
                        ))
                        nav_fig.add_hline(y=1, line_color="#888", line_dash="dash")
                        nav_fig = _dark_layout(nav_fig, f"{pair_name} AB套利净值曲线", height=280)
                        st.plotly_chart(nav_fig, use_container_width=True, key="pc_6")

                        # 回撤图
                        dd_fig = go.Figure()
                        dd_fig.add_trace(go.Scatter(
                            x=result["drawdown"].index, y=result["drawdown"].values * 100,
                            name="回撤%", fill="tozeroy",
                            fillcolor="rgba(255,68,68,0.3)", line=dict(color="#FF4444"),
                        ))
                        dd_fig = _dark_layout(dd_fig, "回撤曲线", height=160)
                        st.plotly_chart(dd_fig, use_container_width=True, key="pc_7")

                    with ch2:
                        # Z-score 与持仓图
                        zs = df_p["zscore"].dropna()
                        pos = df_p["position"]
                        z_fig = go.Figure()
                        z_fig.add_trace(go.Scatter(x=zs.index, y=zs.values,
                                                    name="Z-score", line=dict(color="#FFBB33")))
                        z_fig.add_hline(y=ab_entry_z,  line_color="#00C851", line_dash="dot",
                                        annotation_text="入场上")
                        z_fig.add_hline(y=-ab_entry_z, line_color="#FF4444", line_dash="dot",
                                        annotation_text="入场下")
                        z_fig.add_hline(y=0,  line_color="#888", line_dash="dash")
                        z_fig = _dark_layout(z_fig, "比价 Z-score 走势", height=220)
                        st.plotly_chart(z_fig, use_container_width=True, key="pc_8")

                        # 比价走势
                        ratio_fig = go.Figure()
                        ratio_fig.add_trace(go.Scatter(
                            x=df_p.index, y=df_p["ratio"], name="比价", line=dict(color="#9c27b0")))
                        ratio_fig.add_trace(go.Scatter(
                            x=df_p.index, y=df_p["ratio_mean"], name="均值",
                            line=dict(color="#888", dash="dash")))
                        ratio_fig = _dark_layout(ratio_fig, "A/B 比价走势", height=220)
                        st.plotly_chart(ratio_fig, use_container_width=True, key="pc_9")

                    # 逐笔交易
                    if result["trades"]:
                        st.divider()
                        st.subheader("逐笔交易记录")
                        trade_df = pd.DataFrame(result["trades"])
                        st.dataframe(
                            trade_df, use_container_width=True, hide_index=True,
                            column_config={
                                "pnl_pct": st.column_config.NumberColumn("盈亏%", format="%+.3f%%"),
                                "hold_days": st.column_config.NumberColumn("持仓天", format="%d"),
                            },
                        )

                    # 保存结果供日报使用
                    st.session_state["_ab_bt_result"] = result
                    st.session_state["_ab_bt_name"]   = pair_name

    # ══════════════════════════════════════════════════════════════
    # Tab3：强弱对冲详情 + 回测
    # ══════════════════════════════════════════════════════════════
    with tab_strength:
        st.subheader("个股 vs 上证50 强弱对冲")
        st.caption("计算个股相对上证50 ETF(510050)的 20 日收益差，偏离历史均值触发对冲信号")

        import yfinance as _yf_hedge
        cache    = st.session_state.get("cache", {})
        stocks   = st.session_state.get("stocks", [])
        name_map = load_stock_names()

        col1, col2, col3 = st.columns([3, 2, 2])
        with col1:
            avail = [s for s in stocks if s in cache and not cache[s].get("df", pd.DataFrame()).empty]
            if not avail:
                st.warning("请先加载股票数据")
                st.stop()
            str_sym = st.selectbox(
                "选择个股",
                avail,
                format_func=lambda s: f"{s}  {name_map.get(s, '')}",
                key="str_sym_sel",
            )
        with col2:
            str_period = st.selectbox("回测周期", ["1y", "2y", "3y"], index=1, key="str_period")
        with col3:
            str_ret_w = st.slider("动量窗口（日）", 5, 60, 20, 5, key="str_ret_win")

        col4, col5, col6 = st.columns(3)
        with col4:
            str_entry_z = st.slider("入场阈值 Z", 0.5, 3.0, 1.5, 0.1, key="str_entry_z")
        with col5:
            str_exit_z  = st.slider("出场阈值 Z", 0.1, 1.5, 0.5, 0.1, key="str_exit_z")
        with col6:
            str_signal_w = st.slider("信号窗口（日）", 30, 120, 60, 10, key="str_sig_win")

        run_str = st.button("▶ 运行强弱对冲回测", type="primary", key="run_str_bt")
        if not run_str:
            st.info("调整参数后点击「运行强弱对冲回测」")
        else:
            with st.spinner(f"加载 {str_sym} & 上证50 数据…"):
                stock_s = _yf_hedge.Ticker(str_sym).history(period=str_period, interval="1d",
                                                      auto_adjust=True)["Close"]
                if hasattr(stock_s.index, "tz") and stock_s.index.tz is not None:
                    stock_s.index = stock_s.index.tz_localize(None)
                stock_s.index = pd.to_datetime(stock_s.index)
                index_s = fetch_index_data(SSE50_SYMBOL, str_period)

            if stock_s.empty or index_s.empty:
                st.error("数据获取失败")
            else:
                rs_df  = calc_relative_strength(stock_s, index_s,
                                                 ret_window=str_ret_w,
                                                 signal_window=str_signal_w)
                rs_df  = gen_strength_signals(rs_df, entry_z=str_entry_z, exit_z=str_exit_z)
                result = backtest_strength(rs_df)

                if not result.get("success"):
                    st.error(result.get("message", "回测失败"))
                else:
                    m = result["metrics"]
                    sym_name = name_map.get(str_sym, str_sym)

                    c1, c2, c3, c4, c5, c6 = st.columns(6)
                    c1.metric("年化收益",  f"{m['ann_return']:+.2f}%")
                    c2.metric("夏普比率",  f"{m['sharpe']:.3f}")
                    c3.metric("最大回撤",  f"{m['max_drawdown']:.2f}%")
                    c4.metric("胜率",      f"{m['win_rate']:.1f}%")
                    c5.metric("交易次数",  m['total_trades'])
                    c6.metric("平均持仓",  f"{m['avg_hold_days']:.0f}天")

                    st.divider()
                    ch1, ch2 = st.columns([3, 2])

                    with ch1:
                        nav_fig = go.Figure()
                        nav_fig.add_trace(go.Scatter(
                            x=result["nav"].index, y=result["nav"].values,
                            name="对冲净值", line=dict(color="#00C851", width=2),
                            fill="tozeroy", fillcolor="rgba(0,200,81,0.08)",
                        ))
                        # 对比买入持有个股
                        stock_bh = (stock_s / stock_s.iloc[0]).reindex(result["nav"].index).ffill()
                        nav_fig.add_trace(go.Scatter(
                            x=stock_bh.index, y=stock_bh.values,
                            name=f"持有{sym_name}", line=dict(color="#888", dash="dot"),
                        ))
                        nav_fig.add_hline(y=1, line_color="#555", line_dash="dash")
                        nav_fig = _dark_layout(nav_fig, f"{sym_name} 强弱对冲 vs 持有净值", height=300)
                        st.plotly_chart(nav_fig, use_container_width=True, key="pc_10")

                        dd_fig = go.Figure()
                        dd_fig.add_trace(go.Scatter(
                            x=result["drawdown"].index, y=result["drawdown"].values * 100,
                            fill="tozeroy", fillcolor="rgba(255,68,68,0.3)",
                            line=dict(color="#FF4444"), name="回撤%",
                        ))
                        dd_fig = _dark_layout(dd_fig, "回撤曲线", height=160)
                        st.plotly_chart(dd_fig, use_container_width=True, key="pc_11")

                    with ch2:
                        # 相对强弱 Z-score
                        z_fig = go.Figure()
                        z_fig.add_trace(go.Scatter(
                            x=rs_df.index, y=rs_df["rel_zscore"],
                            name="相对强弱Z", line=dict(color="#FFBB33"),
                        ))
                        # 持仓色条
                        long_mask  = rs_df["position"] > 0
                        short_mask = rs_df["position"] < 0
                        if long_mask.any():
                            z_fig.add_trace(go.Scatter(
                                x=rs_df[long_mask].index,
                                y=rs_df[long_mask]["rel_zscore"],
                                mode="markers", marker=dict(color="#00C851", size=4),
                                name="多股空指",
                            ))
                        if short_mask.any():
                            z_fig.add_trace(go.Scatter(
                                x=rs_df[short_mask].index,
                                y=rs_df[short_mask]["rel_zscore"],
                                mode="markers", marker=dict(color="#FF4444", size=4),
                                name="空股多指",
                            ))
                        z_fig.add_hline(y=str_entry_z,  line_color="#00C851", line_dash="dot")
                        z_fig.add_hline(y=-str_entry_z, line_color="#FF4444", line_dash="dot")
                        z_fig.add_hline(y=0, line_color="#555", line_dash="dash")
                        z_fig = _dark_layout(z_fig, "相对强弱 Z-score 与信号", height=260)
                        st.plotly_chart(z_fig, use_container_width=True, key="pc_12")

                        # 收益分解
                        s_ret_cum = (rs_df["s_ret"].cumsum() * 100).rename("个股累计%")
                        i_ret_cum = (rs_df["i_ret"].cumsum() * 100).rename("指数累计%")
                        dec_fig = go.Figure()
                        dec_fig.add_trace(go.Scatter(
                            x=s_ret_cum.index, y=s_ret_cum.values,
                            name="个股",  line=dict(color="#33B5E5")))
                        dec_fig.add_trace(go.Scatter(
                            x=i_ret_cum.index, y=i_ret_cum.values,
                            name="上证50", line=dict(color="#888", dash="dot")))
                        dec_fig = _dark_layout(dec_fig, "个股 vs 上证50 累计收益%", height=260)
                        st.plotly_chart(dec_fig, use_container_width=True, key="pc_13")

                    if result["trades"]:
                        st.divider()
                        st.subheader("逐笔交易记录")
                        trade_df = pd.DataFrame(result["trades"])
                        trade_df["direction"] = trade_df["direction"].replace(
                            {"多A空B": "多股空指", "空A多B": "空股多指"})
                        st.dataframe(
                            trade_df, use_container_width=True, hide_index=True,
                            column_config={
                                "pnl_pct":  st.column_config.NumberColumn("盈亏%",  format="%+.3f%%"),
                                "hold_days": st.column_config.NumberColumn("持仓天", format="%d"),
                            },
                        )

                    st.session_state["_str_bt_result"] = result
                    st.session_state["_str_sym_name"]  = sym_name

    # ══════════════════════════════════════════════════════════════
    # Tab4：套利日报
    # ══════════════════════════════════════════════════════════════
    with tab_report:
        st.subheader("📋 对冲套利日报")

        col1, col2 = st.columns([3, 1])
        with col1:
            report_entry_z = st.slider("日报信号阈值 Z", 0.8, 2.5, 1.5, 0.1, key="rpt_entry_z")
        with col2:
            st.markdown("")
            gen_rpt = st.button("🗞 生成日报", type="primary", key="gen_rpt_btn", use_container_width=True)

        if not gen_rpt:
            st.info("点击「生成日报」扫描全部对冲机会并生成今日报告")
        else:
            name_map = load_stock_names()
            loaded_syms = [
                s for s in st.session_state.get("stocks", [])
                if s in st.session_state.get("cache", {})
                and not st.session_state["cache"][s].get("df", pd.DataFrame()).empty
            ]

            with st.spinner("扫描所有对冲机会，生成日报…"):
                ab_sigs  = get_current_ab_signals(entry_z=report_entry_z, period="1y")
                str_sigs = get_current_strength_signals(
                    loaded_syms, name_map, entry_z=report_entry_z, period="1y"
                )
                ab_res  = st.session_state.get("_ab_bt_result", {})
                str_res = st.session_state.get("_str_bt_result", {})
                report  = generate_daily_report(ab_sigs, str_sigs, ab_res, str_res)

            st.markdown(report)

            # 下载
            st.download_button(
                "📥 下载日报 (Markdown)",
                report.encode("utf-8"),
                file_name=f"hedge_report_{datetime.now().strftime('%Y%m%d')}.md",
                mime="text/markdown",
            )

    # ══════════════════════════════════════════════════════════════
    # Tab5：AI增强套利
    # ══════════════════════════════════════════════════════════════
    with tab_ai:
        st.subheader("🧠 Qlib + LLM 多智能体增强套利")
        st.caption("5 AI 代理投票 · Half-Kelly 仓位 · 风控引擎 · 量化回测")

        try:
            from modules.qlib_signals import SignalGenerator
            from modules.llm_agents import run_voting
            from modules.qlib_hedge_engine import (
                QlibHedgeEngine, generate_daily_report as ai_gen_report,
                sweep_strategies, sweep_results_to_df, DEFAULT_PARAM_GRID,
            )
            from modules.hedge_system.app_settings import (
                get_setting, get_setting_float, get_setting_int,
                set_settings, ensure_defaults,
                KEY_CAPITAL, KEY_LLM_PROVIDER, KEY_AI_ENTRY_Z,
            )
            from modules.hedge_system.api_keys import (
                get_api_key as _get_api_key, set_api_key as _set_api_key,
            )
            ensure_defaults()
        except Exception as _e:
            st.error(f"AI增强模块加载失败：{_e}")
            st.stop()

        # ── 从 DB 读取持久化配置 ──────────────────────────────────
        _db_capital   = get_setting_float(KEY_CAPITAL,      100000)
        _db_provider  = get_setting(KEY_LLM_PROVIDER,      "anthropic")
        _db_entry_z   = get_setting_float(KEY_AI_ENTRY_Z,  1.5)
        _db_key_ant   = _get_api_key("anthropic")
        _db_key_oai   = _get_api_key("openai")

        _provider_map = {
            "anthropic (Claude Haiku)": "anthropic",
            "openai (GPT-4o-mini)":     "openai",
            "规则代理（免费）":           "",
        }
        _provider_map_r = {"anthropic": "anthropic (Claude Haiku)",
                           "openai":    "openai (GPT-4o-mini)",
                           "":          "规则代理（免费）"}
        _prov_options   = list(_provider_map.keys())
        _saved_label    = _provider_map_r.get(_db_provider, "anthropic (Claude Haiku)")

        # ── 配置区 ────────────────────────────────────────────────
        with st.expander("⚙️ 系统配置", expanded=True):
            cfg_col1, cfg_col2, cfg_col3, cfg_col4 = st.columns(4)
            with cfg_col1:
                ai_capital = st.number_input(
                    "总资金 (元)", min_value=50000, max_value=5000000,
                    value=int(_db_capital), step=10000, key="ai_capital",
                )
            with cfg_col2:
                ai_provider = st.selectbox(
                    "LLM 服务商", _prov_options,
                    index=_prov_options.index(_saved_label),
                    key="ai_provider_sel",
                )
                ai_provider_id = _provider_map[ai_provider]
            with cfg_col3:
                _key_label = ("Anthropic API Key" if ai_provider_id == "anthropic"
                              else "OpenAI API Key" if ai_provider_id == "openai"
                              else "无需 API Key")
                # 独立 key 存储，切换服务商时各自保留
                if ai_provider_id == "anthropic":
                    _api_ss_key   = "ai_apikey_anthropic"
                    _api_db_val   = _db_key_ant
                elif ai_provider_id == "openai":
                    _api_ss_key   = "ai_apikey_openai"
                    _api_db_val   = _db_key_oai
                else:
                    _api_ss_key   = "ai_apikey_none"
                    _api_db_val   = ""
                # 首次渲染时用 DB 值初始化 session_state
                if _api_ss_key not in st.session_state:
                    st.session_state[_api_ss_key] = _api_db_val
                ai_api_key = st.text_input(
                    _key_label, type="password",
                    key=_api_ss_key,
                    disabled=(ai_provider_id == ""),
                )
            with cfg_col4:
                ai_entry_z = st.slider(
                    "入场 Z-score 阈值", 1.0, 2.5,
                    float(_db_entry_z), 0.1, key="ai_entry_z",
                )

            # 保存按钮
            save_col, info_col = st.columns([1, 3])
            with save_col:
                if st.button("💾 保存配置", key="ai_save_cfg", use_container_width=True):
                    set_settings({
                        KEY_CAPITAL:      str(ai_capital),
                        KEY_LLM_PROVIDER: ai_provider_id or "anthropic",
                        KEY_AI_ENTRY_Z:   str(ai_entry_z),
                    })
                    if ai_api_key and ai_provider_id:
                        _set_api_key(ai_provider_id, ai_api_key)
                    st.success("配置已保存到数据库 ✓")
            with info_col:
                if ai_provider_id == "anthropic":
                    st.caption("Claude Haiku：每百万 token ≈ $0.25，5代理并行约 5~10秒/次，适合高频使用")
                elif ai_provider_id == "openai":
                    st.caption("GPT-4o-mini：每百万 input token ≈ $0.15，响应略慢，需开通 OpenAI API")
                else:
                    st.caption("规则代理：无需 API Key，基于量化规则打分，适合回测和无网络环境")

        st.divider()

        # ── 功能按钮区 ────────────────────────────────────────────
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        with btn_col1:
            run_scan_btn = st.button("📡 扫描今日AI信号", type="primary",
                                     key="ai_scan_btn", use_container_width=True)
        with btn_col2:
            run_bt_btn = st.button("🔬 运行AI增强回测", key="ai_bt_btn", use_container_width=True)
        with btn_col3:
            gen_ai_rpt_btn = st.button("📰 生成AI日报", key="ai_rpt_btn", use_container_width=True)

        # ── 扫描今日信号 ──────────────────────────────────────────
        if run_scan_btn:
            name_map = load_stock_names()
            loaded_syms = [
                s for s in st.session_state.get("stocks", [])
                if s in st.session_state.get("cache", {})
                and not st.session_state["cache"][s].get("df", pd.DataFrame()).empty
            ]
            _ss_key_now = "anthropic_api_key" if ai_provider_id == "anthropic" else "openai_api_key"
            api_key = st.session_state.get(_ss_key_now) or ""
            engine = QlibHedgeEngine(capital=ai_capital, api_key=api_key,
                                     llm_provider=ai_provider_id or "anthropic")

            with st.spinner("正在扫描信号并运行5代理投票，请稍候…"):
                decisions = engine.run_daily_scan(symbols=loaded_syms, name_map=name_map)

            st.session_state["_ai_decisions"] = decisions
            st.session_state["_ai_capital"] = ai_capital

            if not decisions:
                st.warning("当前无满足条件的信号（Z-score 未达阈值或风控拦截）")
            else:
                st.success(f"扫描完成，发现 {len(decisions)} 个信号")

        if "_ai_decisions" in st.session_state:
            decisions = st.session_state.get("_ai_decisions", [])
            if decisions:
                st.markdown("#### 今日信号决策表")
                rows = []
                for d in decisions:
                    sig = d.signal
                    vr  = d.voting
                    rows.append({
                        "标的": sig.pair_name,
                        "类型": sig.signal_type,
                        "方向": sig.direction,
                        "Z分": round(sig.zscore, 2),
                        "偏离%": round(sig.spread_pct, 2),
                        "是否开仓": "✅ 允许" if d.allow_trade else "❌ 拒绝",
                        "AI赞成": f"{vr.yes_votes}/5" if vr else "—",
                        "仓位倍数": round(vr.final_size_mult, 2) if vr else "—",
                        "止损%": f"{round(vr.final_stop_pct * 100, 1)}%" if vr else "—",
                        "拒绝原因": getattr(d, "reject_reason", "") or "",
                    })
                dec_df = pd.DataFrame(rows)
                st.dataframe(
                    dec_df.style.applymap(
                        lambda v: "color: green" if v == "✅ 允许" else ("color: red" if v == "❌ 拒绝" else ""),
                        subset=["是否开仓"]
                    ),
                    use_container_width=True,
                )

                # 代理投票详情
                with st.expander("🗳️ 代理投票详情"):
                    for d in decisions:
                        if d.voting and d.voting.agent_votes:
                            st.markdown(f"**{d.signal.pair_name}** — {d.signal.direction}")
                            vote_rows = []
                            for av in d.voting.agent_votes:
                                vote_rows.append({
                                    "代理": av.agent,
                                    "投票": "✅ 赞成" if av.vote else "❌ 反对",
                                    "置信度": f"{round(av.confidence * 100)}%",
                                    "理由": av.reason,
                                    "风险提示": av.concerns or "",
                                })
                            st.dataframe(pd.DataFrame(vote_rows), use_container_width=True)
                            st.divider()

        # ── 回测模块（配置区常驻，避免按钮嵌套问题）────────────────
        st.markdown("#### 🔬 AI增强回测")
        with st.expander("回测参数配置", expanded=("_ai_bt_result" not in st.session_state)):
            bt_type = st.radio("回测类型", ["AB股套利", "强弱对冲（个股 vs 上证50）"],
                               horizontal=True, key="ai_bt_type")
            bt_col1, bt_col2, bt_col3, bt_col4 = st.columns(4)
            with bt_col1:
                if bt_type == "AB股套利":
                    bt_pair = st.selectbox("选择AB对", list(AB_PAIRS.keys()), key="ai_bt_pair")
                    bt_strength_sym = None
                else:
                    name_map_bt = load_stock_names()
                    cache_bt    = st.session_state.get("cache", {})
                    loaded_syms_bt = [s for s in st.session_state.get("stocks", [])
                                      if s in cache_bt and not cache_bt[s].get("df", pd.DataFrame()).empty]
                    bt_strength_sym = st.selectbox(
                        "选择个股", loaded_syms_bt,
                        format_func=lambda s: f"{name_map_bt.get(s, s)}({s})",
                        key="ai_bt_str_sym"
                    ) if loaded_syms_bt else None
                    bt_pair = None
            with bt_col2:
                bt_period = st.selectbox("回溯周期", ["6mo", "1y", "2y"], index=1, key="ai_bt_period")
            with bt_col3:
                bt_stop_raw = st.slider("止损% (0=自适应)", 0.0, 5.0, 0.0, 0.5, key="ai_bt_stop")
                bt_stop = None if bt_stop_raw == 0.0 else bt_stop_raw / 100
            with bt_col4:
                bt_tp_raw = st.slider("止盈% (0=自适应)", 0.0, 8.0, 0.0, 0.5, key="ai_bt_tp")
                bt_tp = None if bt_tp_raw == 0.0 else bt_tp_raw / 100
            use_llm_sim = st.checkbox("使用LLM规则模拟投票（无需API Key，适合回测）",
                                       value=True, key="ai_bt_llm_sim")
            if bt_stop is None:
                st.caption("止损/止盈 = 0 时使用自适应模式：按市场 regime 动态调整（高波动用更宽止损）")

        if run_bt_btn:
            engine = QlibHedgeEngine(capital=ai_capital, api_key=None,
                                     llm_provider=ai_provider_id or "anthropic")
            _spin_label = (f"正在回测 AB 对 [{bt_pair}]…" if bt_type == "AB股套利"
                           else f"正在回测强弱对冲 [{bt_strength_sym}]…")
            with st.spinner(_spin_label):
                try:
                    if bt_type == "AB股套利":
                        if not bt_pair:
                            st.error("请选择 AB 对")
                        else:
                            bt_result = engine.backtest(
                                ab_pair_name=bt_pair, period=bt_period,
                                entry_z=ai_entry_z, stop_pct=bt_stop, tp_pct=bt_tp,
                                use_llm_simulation=use_llm_sim,
                            )
                            st.session_state["_ai_bt_result"] = bt_result
                    else:
                        if not bt_strength_sym:
                            st.error("请先加载股票数据并选择个股")
                        else:
                            name_map_bt2 = load_stock_names()
                            bt_result = engine.backtest_strength(
                                symbol=bt_strength_sym,
                                name=name_map_bt2.get(bt_strength_sym, bt_strength_sym),
                                period=bt_period,
                                entry_z=ai_entry_z,
                                stop_pct=bt_stop, tp_pct=bt_tp,
                                use_llm_simulation=use_llm_sim,
                            )
                            st.session_state["_ai_bt_result"] = bt_result
                except Exception as _bt_err:
                    st.error(f"回测异常：{_bt_err}")
                    logger.exception("AI backtest error")

        if "_ai_bt_result" in st.session_state:
            bt_result = st.session_state["_ai_bt_result"]
            if not bt_result.get("success"):
                st.warning(f"回测未产生结果：{bt_result.get('message', '数据不足或无交易信号')}")
            else:
                m  = bt_result["metrics"]
                st.markdown("#### 回测结果")
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("总收益",   f"{m['total_return']:+.1f}%")
                m2.metric("年化收益", f"{m['ann_return']:+.1f}%")
                m3.metric("最大回撤", f"{m['max_drawdown']:.1f}%")
                m4.metric("胜率",     f"{m['win_rate']:.1f}%")
                m5.metric("Sharpe",   f"{m['sharpe']:.2f}")
                m6.metric("总交易",   m['total_trades'])

                # NAV 曲线 + 回撤曲线
                nav_s = bt_result.get("nav")
                dd_s  = bt_result.get("drawdown")
                if nav_s is not None and len(nav_s) > 0:
                    from plotly.subplots import make_subplots as _msp
                    import plotly.graph_objects as _go_ai
                    fig_nav = _msp(rows=2, cols=1, shared_xaxes=True,
                                   row_heights=[0.65, 0.35],
                                   subplot_titles=("策略净值曲线", "回撤"))
                    fig_nav.add_trace(_go_ai.Scatter(
                        x=nav_s.index, y=nav_s.values,
                        mode="lines", name="净值", line=dict(color="#1f77b4", width=2)
                    ), row=1, col=1)
                    if dd_s is not None:
                        fig_nav.add_trace(_go_ai.Scatter(
                            x=dd_s.index, y=dd_s.values * 100,
                            mode="lines", name="回撤%", fill="tozeroy",
                            line=dict(color="#d62728", width=1)
                        ), row=2, col=1)
                    fig_nav.update_layout(height=420, margin=dict(l=40, r=20, t=40, b=30),
                                          showlegend=False)
                    st.plotly_chart(fig_nav, use_container_width=True, key="pc_14")

                # 指标详情
                with st.expander("📊 详细指标"):
                    detail_cols = st.columns(4)
                    detail_cols[0].metric("年化波动率", f"{m['ann_vol']:.1f}%")
                    detail_cols[1].metric("平均盈利",   f"{m['avg_win_pct']:+.2f}%")
                    detail_cols[2].metric("平均亏损",   f"{m['avg_loss_pct']:+.2f}%")
                    detail_cols[3].metric("盈利因子",   f"{m['profit_factor']:.2f}")
                    detail_cols2 = st.columns(4)
                    detail_cols2[0].metric("平均持仓", f"{m['avg_hold_days']:.1f} 日")
                    detail_cols2[1].metric("每笔成本", f"{m.get('avg_cost_pct', 0.46):.3f}%")
                    detail_cols2[2].metric("平均仓位", f"{m.get('avg_position_pct', 0.1)*100:.1f}%")
                    detail_cols2[3].metric("最高仓位", f"{m.get('max_position_pct', 0.2)*100:.1f}%")

                # 交易记录
                trades = bt_result.get("trades", [])
                if trades:
                    with st.expander(f"📋 交易记录（共 {len(trades)} 笔）"):
                        tr_rows = []
                        for t in trades:
                            tr_rows.append({
                                "入场日":   t.entry_date,
                                "出场日":   t.exit_date,
                                "方向":     t.direction,
                                "入场Z":    round(t.entry_zscore, 2),
                                "PnL%":     round(t.pnl_pct, 3),
                                "持仓天":   t.hold_days,
                                "出场原因": t.exit_reason,
                                "AI票数":   t.yes_votes,
                            })
                        tr_df = pd.DataFrame(tr_rows)
                        st.dataframe(
                            tr_df.style.applymap(
                                lambda v: "color:green" if isinstance(v, float) and v > 0
                                          else ("color:red" if isinstance(v, float) and v < 0 else ""),
                                subset=["PnL%"]
                            ),
                            use_container_width=True,
                        )

                # 出场原因分布
                exit_counts = bt_result.get("exit_counts", {})
                if exit_counts:
                    ec_labels = {"take_profit": "止盈", "stop_loss": "止损",
                                 "signal_close": "信号回归", "max_hold": "超期",
                                 "forced_weekend": "周末强平"}
                    import plotly.express as _px_ai
                    ec_df = pd.DataFrame([
                        {"出场原因": ec_labels.get(k, k), "笔数": v}
                        for k, v in exit_counts.items()
                    ])
                    fig_ec = _px_ai.pie(ec_df, names="出场原因", values="笔数",
                                        title="出场原因分布", height=280)
                    fig_ec.update_layout(margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_ec, use_container_width=True, key="pc_15")

        # ── AI 日报 ───────────────────────────────────────────────
        if gen_ai_rpt_btn:
            decisions = st.session_state.get("_ai_decisions", [])
            bt_result = st.session_state.get("_ai_bt_result", {})
            capital = st.session_state.get("_ai_capital", ai_capital)

            with st.spinner("生成AI增强日报…"):
                ai_report_md = ai_gen_report(
                    decisions=decisions,
                    capital=capital,
                    backtest_result=bt_result,
                )

            st.markdown(ai_report_md)
            st.download_button(
                "📥 下载AI日报 (Markdown)",
                ai_report_md.encode("utf-8"),
                file_name=f"ai_hedge_report_{datetime.now().strftime('%Y%m%d')}.md",
                mime="text/markdown",
            )

        # ══════════════════════════════════════════════════════════
        # 全局策略扫描优化
        # ══════════════════════════════════════════════════════════
        st.divider()
        st.markdown("#### 🔍 全局策略扫描优化")
        st.caption("遍历所有 AB 对 + 强弱标的 × 参数组合，自动找出历史最优策略")

        with st.expander("🛠️ 扫描配置", expanded=True):
            sw_col1, sw_col2, sw_col3 = st.columns(3)
            with sw_col1:
                sw_scope = st.multiselect(
                    "扫描范围",
                    ["全部AB对（10对）", "强弱对冲（已加载个股）"],
                    default=["全部AB对（10对）"],
                    key="sw_scope",
                )
                sw_max_str = st.slider("强弱对冲最多扫描N只股票", 5, 50, 20, 5,
                                        key="sw_max_str",
                                        disabled="强弱对冲（已加载个股）" not in sw_scope)
            with sw_col2:
                sw_ez_vals = st.multiselect(
                    "入场 Z-score 候选值",
                    [0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5],
                    default=[1.0, 1.2, 1.5, 1.8],
                    key="sw_ez_vals",
                )
                sw_period = st.selectbox("回测周期", ["1y", "2y", "3y"], index=1, key="sw_period")
            with sw_col3:
                sw_stop_adaptive = st.checkbox("止损：自适应（推荐）", value=True, key="sw_stop_adaptive")
                if not sw_stop_adaptive:
                    sw_stop_vals = st.multiselect(
                        "固定止损候选值%",
                        [1.0, 1.5, 2.0, 2.5, 3.0],
                        default=[1.5, 2.0, 2.5],
                        key="sw_stop_vals",
                    )
                else:
                    sw_stop_vals = []
                sw_min_trades = st.slider("最少有效交易次数（过滤）", 2, 10, 3, 1, key="sw_min_trades")
                sw_top_n = st.slider("展示 Top N 策略", 5, 50, 20, 5, key="sw_top_n")

        sw_btn = st.button("🚀 开始全局扫描", type="primary", key="sw_run_btn",
                           use_container_width=True)

        if sw_btn:
            # 构建参数网格
            stop_list = [None] if sw_stop_adaptive else [v / 100 for v in sw_stop_vals]
            if not sw_stop_adaptive and not stop_list:
                stop_list = [None]
            sw_grid = {
                "entry_z":  sw_ez_vals or [1.0, 1.2, 1.5],
                "stop_pct": stop_list,
                "tp_pct":   [None],
            }
            total_combos = (
                (10 if "全部AB对（10对）" in sw_scope else 0) +
                (sw_max_str if "强弱对冲（已加载个股）" in sw_scope else 0)
            ) * len(sw_grid["entry_z"]) * len(sw_grid["stop_pct"])
            st.info(f"预计组合数：约 **{total_combos}** 个（数据拉取后并发计算）")

            # 强弱标的：取成交额最大的 N 只
            sw_str_syms = None
            if "强弱对冲（已加载个股）" in sw_scope:
                cache_sw = st.session_state.get("cache", {})
                loaded_sw = [s for s in st.session_state.get("stocks", [])
                             if s in cache_sw and not cache_sw[s].get("df", pd.DataFrame()).empty]
                # 按成交额排序，取前 N
                def _get_vol(s):
                    df_ = cache_sw[s].get("df", pd.DataFrame())
                    return float(df_["volume"].iloc[-5:].mean()) if not df_.empty and "volume" in df_.columns else 0
                loaded_sw.sort(key=_get_vol, reverse=True)
                sw_str_syms = loaded_sw[:sw_max_str]

            name_map_sw = load_stock_names()

            # 进度条
            sw_prog = st.progress(0, text="⏳ 正在拉取历史数据…")
            sw_status = st.empty()
            _sw_done = [0]

            def _sw_progress_cb(done, total):
                _sw_done[0] = done
                pct = int(done / max(total, 1) * 100)
                sw_prog.progress(pct / 100, text=f"⚙️ 计算中 {done}/{total}…")

            with st.spinner("全局策略扫描中，请耐心等候…"):
                sw_results = sweep_strategies(
                    ab_pairs=list(AB_PAIRS.keys()) if "全部AB对（10对）" in sw_scope else [],
                    strength_syms=sw_str_syms,
                    name_map=name_map_sw,
                    period=sw_period,
                    param_grid=sw_grid,
                    max_workers=8,
                    progress_cb=_sw_progress_cb,
                )

            sw_prog.progress(1.0, text="✅ 扫描完成")
            # 过滤最少交易次数
            sw_results = [r for r in sw_results if r.total_trades >= sw_min_trades]
            st.session_state["_sw_results"] = sw_results
            st.success(f"扫描完成！找到 **{len(sw_results)}** 个有效策略")

        if "_sw_results" in st.session_state and st.session_state["_sw_results"]:
            sw_results = st.session_state["_sw_results"]
            sw_df = sweep_results_to_df(sw_results)

            st.markdown(f"#### 📊 策略排行榜（Top {min(sw_top_n if 'sw_top_n' in st.session_state else 20, len(sw_df))}）")

            # 颜色标注
            top_n = st.session_state.get("sw_top_n", 20)
            display_df = sw_df.head(top_n).reset_index(drop=True)
            display_df.index += 1

            def _color_row(row):
                styles = [""] * len(row)
                idx = row.index.tolist()
                if "年化收益%" in idx:
                    v = row["年化收益%"]
                    styles[idx.index("年化收益%")] = "color:green;font-weight:bold" if v > 5 else ("color:red" if v < 0 else "")
                if "Sharpe" in idx:
                    v = row["Sharpe"]
                    styles[idx.index("Sharpe")] = "color:green;font-weight:bold" if v > 1 else ("color:red" if v < 0 else "")
                if "胜率%" in idx:
                    v = row["胜率%"]
                    styles[idx.index("胜率%")] = "color:green" if v > 55 else ("color:red" if v < 40 else "")
                if "最大回撤%" in idx:
                    v = row["最大回撤%"]
                    styles[idx.index("最大回撤%")] = "color:green" if v > -5 else ("color:red" if v < -15 else "")
                return styles

            st.dataframe(
                display_df.style.apply(_color_row, axis=1),
                use_container_width=True,
                height=min(600, (top_n + 1) * 35 + 50),
            )

            # 最优策略详情
            best = sw_results[0]
            st.markdown("---")
            st.markdown(f"#### 🥇 最优策略：**{best.name}**")
            bc1, bc2, bc3, bc4, bc5 = st.columns(5)
            bc1.metric("综合评分", f"{best.score:.3f}")
            bc2.metric("年化收益", f"{best.ann_return:+.1f}%")
            bc3.metric("Sharpe",   f"{best.sharpe:.2f}")
            bc4.metric("胜率",     f"{best.win_rate:.1f}%")
            bc5.metric("最大回撤", f"{best.max_drawdown:.1f}%")
            st.info(
                f"最优参数：入场 Z={best.entry_z}  止损={best.stop_pct}  止盈={best.tp_pct}  "
                f"类型={'AB套利' if best.strategy_type=='ab_spread' else '强弱对冲'}  "
                f"标的={best.name}"
            )

            # 一键应用最优参数
            if st.button("⚡ 将最优参数应用到回测配置", key="sw_apply_best"):
                st.session_state["ai_entry_z"]  = best.entry_z
                st.session_state["ai_bt_pair"]  = best.name if best.strategy_type == "ab_spread" else None
                st.session_state["ai_bt_period"] = best.period
                st.success(f"已应用最优参数：Z={best.entry_z}，{best.name}，周期={best.period}")
                st.rerun()

            # 下载结果
            st.download_button(
                "📥 下载完整扫描结果 (CSV)",
                sw_df.to_csv(index=False).encode("utf-8"),
                file_name=f"strategy_sweep_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                key="sw_download",
            )

    # ══════════════════════════════════════════════════════════════
    # Tab6：自学习系统
    # ══════════════════════════════════════════════════════════════
    with tab_selflearn:
        _render_self_learning_tab()

    with tab_paper:
        _render_paper_trading_tab()


def _render_paper_trading_tab():
    """模拟交易 UI"""
    st.subheader("📝 模拟交易")
    st.caption("零资金风险实盘演练 · 实时浮动盈亏 · 自动止盈止损 · 绩效统计")

    try:
        from modules.hedge_system.paper_trading import (
            open_position, close_position, auto_check_positions,
            get_open_paper_positions, get_closed_paper_trades,
            get_performance_stats, calc_live_pnl,
        )
        from modules.qlib_signals import AB_PAIRS
    except ImportError as e:
        st.error(f"模块加载失败: {e}")
        return

    # ── 自动检查止盈止损 ──────────────────────────────────────────
    if st.button("🔄 刷新价格 & 自动平仓检查", key="pt_refresh", type="primary"):
        with st.spinner("拉取最新价格…"):
            triggered = auto_check_positions()
        if triggered:
            for t in triggered:
                sign = "+" if t.get("pnl_pct", 0) > 0 else ""
                st.success(f"自动平仓：{t['pair_name']} | {t['reason']} | pnl={sign}{t.get('pnl_pct',0):.2f}%")
        else:
            st.info("无触达止盈/止损的仓位")

    st.divider()

    # ── 布局：左=开仓表单 / 右=当前持仓 ─────────────────────────
    col_form, col_pos = st.columns([1, 2])

    with col_form:
        st.markdown("#### ➕ 手动开仓")
        pair_options = list(AB_PAIRS.keys()) if AB_PAIRS else []
        pair_options = ["自定义"] + pair_options

        with st.form("pt_open_form"):
            sel_pair = st.selectbox("选择标的对", pair_options, key="pt_sel_pair")
            if sel_pair != "自定义" and sel_pair in AB_PAIRS:
                _pair_val     = AB_PAIRS[sel_pair]
                default_long  = _pair_val[0]   # A股
                default_short = _pair_val[1]   # B股
            else:
                default_long  = ""
                default_short = ""

            long_sym  = st.text_input("多头（代码）", value=default_long,  key="pt_long_sym")
            short_sym = st.text_input("空头（代码）", value=default_short, key="pt_short_sym")
            direction = st.text_input("方向描述", value=f"做多{long_sym}做空{short_sym}",
                                      key="pt_direction")

            px_col1, px_col2 = st.columns(2)
            entry_long  = px_col1.number_input("多头入场价", min_value=0.01, value=10.0,
                                                format="%.3f", key="pt_entry_long")
            entry_short = px_col2.number_input("空头入场价", min_value=0.01, value=10.0,
                                                format="%.3f", key="pt_entry_short")

            size_cny   = st.number_input("单腿仓位 (元)", min_value=1000, max_value=500000,
                                          value=10000, step=1000, key="pt_size")
            sl_col, tp_col = st.columns(2)
            sl_pct = sl_col.number_input("止损 (%)", min_value=0.5, max_value=10.0,
                                          value=2.0, step=0.5, key="pt_sl") / 100
            tp_pct = tp_col.number_input("止盈 (%)", min_value=0.5, max_value=20.0,
                                          value=4.0, step=0.5, key="pt_tp") / 100
            note = st.text_input("备注", key="pt_note", placeholder="可选")

            submitted = st.form_submit_button("开仓", type="primary", use_container_width=True)

        if submitted:
            if not long_sym or not short_sym:
                st.error("请填写多头和空头代码")
            elif entry_long <= 0 or entry_short <= 0:
                st.error("入场价必须大于0")
            else:
                tid = open_position(
                    long_sym=long_sym.strip().upper(),
                    short_sym=short_sym.strip().upper(),
                    direction=direction,
                    entry_price_long=entry_long,
                    entry_price_short=entry_short,
                    size_cny=size_cny,
                    stop_loss_pct=sl_pct,
                    take_profit_pct=tp_pct,
                    pair_name=sel_pair if sel_pair != "自定义" else f"{long_sym}/{short_sym}",
                    note=note,
                )
                st.success(f"开仓成功：{tid}")
                st.rerun()

        # ── 从 AI 决策导入 ────────────────────────────────────────
        st.markdown("#### 📥 从AI决策导入")
        ai_decisions = st.session_state.get("sl_last_decisions", [])
        open_ai = [d for d in ai_decisions if d.get("action") == "OPEN"]
        if not open_ai:
            st.caption("暂无AI决策，请先在「🧬 自学习系统」运行盘前决策")
        else:
            for d in open_ai:
                if st.button(
                    f"导入 {d['pair_name']} ({d['direction']})",
                    key=f"pt_import_{d['pair_name']}",
                    use_container_width=True,
                ):
                    ep = d.get("entry_price", {})
                    rm = d.get("risk_metrics", {})
                    tid = open_position(
                        long_sym=d["direction_long"],
                        short_sym=d["direction_short"],
                        direction=d["direction"],
                        entry_price_long=ep.get("long", 0),
                        entry_price_short=ep.get("short", 0),
                        size_cny=d.get("position_size", 10000),
                        stop_loss_pct=rm.get("stop_loss_pct", 0.02),
                        take_profit_pct=rm.get("take_profit_pct", 0.04),
                        pair_name=d["pair_name"],
                        note=f"AI决策导入 ML={d.get('ml_score',0):.3f}",
                    )
                    st.success(f"已导入：{tid}")
                    st.rerun()

    with col_pos:
        st.markdown("#### 📂 当前持仓（实时浮动盈亏）")
        opens = get_open_paper_positions()

        if not opens:
            st.info("暂无持仓，请在左侧开仓")
        else:
            price_cache: dict = {}
            for pos in opens:
                live = calc_live_pnl(pos, price_cache)
                pnl  = live.get("live_pnl_pct")
                pnl_str = f"{pnl:+.2f}%" if pnl is not None else "获取中…"
                color   = "🟢" if (pnl or 0) > 0 else ("🔴" if (pnl or 0) < 0 else "⚪")

                with st.expander(
                    f"{color} {pos['pair_name']}  |  浮盈 {pnl_str}  |  "
                    f"仓位 ¥{pos['size_cny']:,.0f}  |  开仓 {pos['date_open']}",
                    expanded=False,
                ):
                    lc1, lc2, lc3, lc4 = st.columns(4)
                    lc1.metric("多头价", f"¥{pos['entry_price_long']:.3f}",
                               f"现价 ¥{live.get('px_long',0):.3f}" if live.get('px_long') else "N/A")
                    lc2.metric("空头价", f"¥{pos['entry_price_short']:.3f}",
                               f"现价 ¥{live.get('px_short',0):.3f}" if live.get('px_short') else "N/A")
                    lc3.metric("止损", f"{pos['stop_loss_pct']:.1%}")
                    lc4.metric("止盈", f"{pos['take_profit_pct']:.1%}")

                    if pnl is not None:
                        progress_val = min(max((pnl + pos['stop_loss_pct'] * 100) /
                                               (pos['take_profit_pct'] * 100 + pos['stop_loss_pct'] * 100), 0), 1)
                        st.progress(progress_val,
                                    text=f"止损 -{pos['stop_loss_pct']:.1%} ←  {pnl:+.2f}%  → 止盈 +{pos['take_profit_pct']:.1%}")

                    if pos.get("note"):
                        st.caption(f"备注: {pos['note']}")

                    if st.button(f"🚪 手动平仓", key=f"pt_close_{pos['trade_id']}",
                                 use_container_width=True):
                        res = close_position(pos["trade_id"], reason="manual",
                                             exit_long=live.get("px_long", 0),
                                             exit_short=live.get("px_short", 0))
                        if res["ok"]:
                            sign = "+" if res["pnl_pct"] > 0 else ""
                            st.success(f"已平仓 pnl={sign}{res['pnl_pct']:.2f}%")
                        else:
                            st.error(res["msg"])
                        st.rerun()

    # ── 历史交易记录 ──────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📜 历史交易记录")
    closed = get_closed_paper_trades(limit=50)
    if closed:
        rows = []
        for t in closed:
            rows.append({
                "日期": t["date_close"],
                "标的对": t["pair_name"],
                "方向": t["direction"],
                "仓位(元)": f"¥{t['size_cny']:,.0f}",
                "盈亏%": t.get("pnl_pct"),
                "持仓天数": t.get("hold_days", 0),
                "平仓原因": t.get("exit_reason", ""),
                "备注": t.get("note", ""),
            })
        hist_df = pd.DataFrame(rows)

        def _color_pnl(val):
            if isinstance(val, (int, float)):
                return f"color: {'#26a69a' if val > 0 else '#ef5350'}"
            return ""

        st.dataframe(
            hist_df.style.applymap(_color_pnl, subset=["盈亏%"]).format({"盈亏%": "{:+.2f}%"}),
            hide_index=True, use_container_width=True,
        )
    else:
        st.info("暂无历史交易")

    # ── 绩效统计 ──────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📊 绩效统计")
    stats = get_performance_stats()
    if stats.get("total_trades", 0) == 0:
        st.info("完成至少一笔交易后显示绩效统计")
    else:
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("总交易", stats["total_trades"])
        m2.metric("胜率",   f"{stats['win_rate']:.0%}")
        m3.metric("累计盈亏", f"{stats['total_pnl']:+.2f}%")
        m4.metric("盈亏比",  f"{stats['profit_factor']:.2f}x")
        m5.metric("最大回撤", f"-{stats['max_drawdown']:.1%}")
        m6.metric("均持仓天", f"{stats['avg_hold_days']}天")

        nav = stats.get("nav_series", [])
        if len(nav) > 1:
            import plotly.graph_objects as _go_pt
            fig = _go_pt.Figure()
            fig.add_trace(_go_pt.Scatter(
                y=nav, mode="lines+markers", name="净值",
                line=dict(color="#26a69a", width=2),
                fill="tozeroy", fillcolor="rgba(38,166,154,0.1)",
            ))
            fig.add_hline(y=1, line_dash="dash", line_color="#888")
            fig.update_layout(
                height=250, margin=dict(l=40, r=20, t=30, b=30),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0e0"),
                xaxis=dict(showgrid=False, title="交易序号"),
                yaxis=dict(gridcolor="#333", title="净值"),
                title="模拟交易净值曲线",
            )
            st.plotly_chart(fig, use_container_width=True, key="pc_16")

        reasons = stats.get("exit_reasons", {})
        if reasons:
            import plotly.express as _px_pt
            fig_r = _px_pt.pie(
                values=list(reasons.values()),
                names=list(reasons.keys()),
                title="平仓原因分布",
                color_discrete_sequence=["#26a69a", "#ef5350", "#ffa726", "#42a5f5"],
            )
            fig_r.update_layout(height=250, margin=dict(l=0, r=0, t=40, b=0),
                                 paper_bgcolor="rgba(0,0,0,0)",
                                 font=dict(color="#e0e0e0"))
            st.plotly_chart(fig_r, use_container_width=True, key="pc_17")


def _render_self_learning_tab():
    """自学习多智能体对冲系统 UI"""
    st.subheader("🧬 自学习 · 自进化多智能体对冲系统")
    st.caption("Learning → Training → Decision → Review/Evolution — 四闭环自演化")

    try:
        from modules.hedge_system.config import get_config, reload_config
        from modules.hedge_system.feature_engineer import model_info, train_model, count_training_samples
        from modules.hedge_system.agent_memory import get_agent_accuracy, diagnose_agents
        from modules.hedge_system.daily_decision import DailyDecisionEngine, get_open_positions
        from modules.hedge_system.knowledge_base import (
            get_recent_lessons, get_blacklist, add_blacklist,
            build_agent_context,
        )
        from modules.hedge_system.review_engine import run_daily_review, load_review_history
        from modules.hedge_system.app_settings import (
            get_setting, get_setting_float, get_setting_int, get_setting_bool,
            set_settings, ensure_defaults,
            KEY_CAPITAL, KEY_LLM_PROVIDER,
            KEY_AB_Z_ENTRY, KEY_ML_MIN_SCORE, KEY_MIN_YES_VOTES,
            KEY_MAX_HOLD_DAYS, KEY_USE_WEIGHTED_VOTE,
        )
        from modules.hedge_system.api_keys import (
            get_api_key as _sl_get_api_key, set_api_key as _sl_set_api_key,
            list_providers as _sl_list_providers,
        )
        ensure_defaults()
    except ImportError as e:
        st.error(f"自学习模块加载失败：{e}")
        st.info("请确认 `modules/hedge_system/` 目录完整")
        return

    cfg = get_config()

    # ── 顶部状态栏 ────────────────────────────────────────────────
    st.markdown("#### 📊 系统状态")
    c1, c2, c3, c4 = st.columns(4)
    mi = model_info()
    open_pos = get_open_positions()
    agent_acc = get_agent_accuracy(window=cfg.evolve_window)
    avg_acc = sum(agent_acc.values()) / max(len(agent_acc), 1)
    with c1:
        st.metric("ML 模型", "已训练 ✅" if mi.get("trained") else "未训练 ⚠️",
                  f"AUC {mi.get('auc', 0):.3f}" if mi.get("trained") else "需运行训练")
    with c2:
        st.metric("训练样本", mi.get("n_samples", 0) if mi.get("trained") else 0,
                  f"正例率 {mi.get('pos_rate', 0):.0%}" if mi.get("trained") else "")
    with c3:
        st.metric("当前持仓", f"{len(open_pos)} 对",
                  f"总资金 ¥{cfg.capital:,.0f}")
    with c4:
        st.metric("代理平均准确率", f"{avg_acc:.1%}",
                  f"窗口 {cfg.evolve_window} 笔")

    st.divider()

    # ── 左右布局：配置 + 操作 ─────────────────────────────────────
    left_col, right_col = st.columns([1, 2])

    with left_col:
        st.markdown("#### ⚙️ 系统配置")
        with st.expander("参数配置", expanded=True):
            # 从 DB 读取持久化值作为 widget 初始值
            _db_sl_capital   = get_setting_float(KEY_CAPITAL,         cfg.capital)
            _db_sl_ab_z      = get_setting_float(KEY_AB_Z_ENTRY,      cfg.ab_z_entry)
            _db_sl_ml        = get_setting_float(KEY_ML_MIN_SCORE,    cfg.ml_min_score)
            _db_sl_votes     = get_setting_int  (KEY_MIN_YES_VOTES,   cfg.min_yes_votes)
            _db_sl_hold      = get_setting_int  (KEY_MAX_HOLD_DAYS,   cfg.max_hold_days)
            _db_sl_weighted  = get_setting_bool (KEY_USE_WEIGHTED_VOTE, cfg.use_weighted_vote)
            _db_sl_provider  = get_setting      (KEY_LLM_PROVIDER,   cfg.llm_provider)
            _db_sl_key_ant   = _sl_get_api_key("anthropic")
            _db_sl_key_oai   = _sl_get_api_key("openai")

            new_capital   = st.number_input("总资金 (元)", 50000, 5000000,
                                             int(_db_sl_capital), 10000, key="sl_capital")
            new_ab_z      = st.slider("AB入场 Z 阈值", 0.8, 3.0, float(_db_sl_ab_z), 0.1,
                                      key="sl_ab_z")
            new_ml_score  = st.slider("ML最低分", 0.40, 0.80, float(_db_sl_ml), 0.01,
                                      key="sl_ml_score")
            new_min_votes = st.slider("最少赞成票", 2, 5, int(_db_sl_votes), 1,
                                      key="sl_min_votes")
            new_hold_days = st.slider("最长持仓天数", 1, 15, int(_db_sl_hold), 1,
                                      key="sl_hold_days")
            new_weighted  = st.toggle("启用加权投票", value=bool(_db_sl_weighted),
                                      key="sl_weighted")

            _pmap = {
                "anthropic (Claude Haiku)": "anthropic",
                "openai (GPT-4o-mini)":     "openai",
                "规则代理（免费）":            "rule",
            }
            _pmap_r = {v: k for k, v in _pmap.items()}
            _prov_options     = list(_pmap.keys())
            _saved_prov_label = _pmap_r.get(_db_sl_provider, "anthropic (Claude Haiku)")
            sl_provider = st.selectbox(
                "LLM 服务商", _prov_options,
                index=_prov_options.index(_saved_prov_label),
                key="sl_provider_sel",
            )
            _prov = _pmap[sl_provider]

            # API Key：按服务商分两个独立 session_state key，首次从 DB 初始化
            if _prov == "anthropic":
                _sl_api_ss = "sl_apikey_anthropic"
                _sl_db_key = _db_sl_key_ant
            elif _prov == "openai":
                _sl_api_ss = "sl_apikey_openai"
                _sl_db_key = _db_sl_key_oai
            else:
                _sl_api_ss = None
                _sl_db_key = ""

            sl_api_key = ""
            if _prov != "rule" and _sl_api_ss:
                if _sl_api_ss not in st.session_state:
                    st.session_state[_sl_api_ss] = _sl_db_key
                sl_api_key = st.text_input("API Key", type="password", key=_sl_api_ss)

            if st.button("💾 保存配置", key="sl_save_cfg", use_container_width=True):
                _sl_to_save = {
                    KEY_CAPITAL:           str(new_capital),
                    KEY_AB_Z_ENTRY:        str(new_ab_z),
                    KEY_ML_MIN_SCORE:      str(new_ml_score),
                    KEY_MIN_YES_VOTES:     str(new_min_votes),
                    KEY_MAX_HOLD_DAYS:     str(new_hold_days),
                    KEY_USE_WEIGHTED_VOTE: "true" if new_weighted else "false",
                    KEY_LLM_PROVIDER:      _prov if _prov != "rule" else "rule",
                }
                set_settings(_sl_to_save)
                if sl_api_key and _prov not in ("rule",):
                    _sl_set_api_key(_prov, sl_api_key)
                # 同步更新 SystemConfig 内存对象
                cfg.capital           = new_capital
                cfg.ab_z_entry        = new_ab_z
                cfg.ml_min_score      = new_ml_score
                cfg.min_yes_votes     = new_min_votes
                cfg.max_hold_days     = new_hold_days
                cfg.use_weighted_vote = new_weighted
                cfg.llm_provider      = _prov if _prov != "rule" else "anthropic"
                cfg.save()
                reload_config()
                st.success("配置已保存到数据库 ✓")
                st.rerun()

        st.markdown("#### 🔧 模型训练")
        train_info = f"样本 {mi.get('n_samples',0)} | AUC {mi.get('auc',0):.3f}" if mi.get("trained") else "尚未训练"
        st.caption(train_info)
        if st.button("🏋️ 重新训练 ML 模型", key="sl_train_btn", use_container_width=True):
            with st.spinner("训练中…"):
                ok = train_model(force=True)
            if ok:
                mi2 = model_info()
                st.success(f"训练完成 — 样本 {mi2.get('n_samples',0)} | AUC {mi2.get('auc',0):.3f}")
            else:
                cur = count_training_samples()
                st.warning(f"训练失败：当前样本 {cur} 条（需 ≥15），请先运行 Bootstrap")

        if st.button("🌱 Bootstrap 初始训练数据", key="sl_bootstrap_btn", use_container_width=True):
            prog_bar  = st.progress(0, text="准备中…")
            prog_text = st.empty()

            def _progress_cb(pair_name, done, total):
                pct = int(done / max(total, 1) * 100)
                prog_bar.progress(pct, text=f"回测 {pair_name} ({done}/{total})")
                prog_text.caption(f"已处理 {done}/{total} 对")

            try:
                from run_daily_hedge import _bootstrap_training_data
                total_written = _bootstrap_training_data(progress_cb=_progress_cb)
                prog_bar.progress(100, text="回测完成")
                prog_text.empty()
                ok = train_model(force=True)
                if ok:
                    mi2 = model_info()
                    st.success(f"Bootstrap 完成：写入 {total_written} 条样本，模型 AUC={mi2.get('auc',0):.3f}")
                else:
                    cur = count_training_samples()
                    st.warning(f"Bootstrap 写入 {total_written} 条，当前总样本 {cur} 条，训练仍未达阈值")
            except Exception as _e:
                st.error(f"Bootstrap 失败: {_e}")

    with right_col:
        # ── 盘前决策 ──────────────────────────────────────────────
        st.markdown("#### 🎯 盘前决策引擎")
        decision_col1, decision_col2 = st.columns(2)
        with decision_col1:
            run_decision_btn = st.button(
                "▶️ 运行盘前决策", type="primary", key="sl_run_decision",
                use_container_width=True,
            )
        with decision_col2:
            run_review_btn = st.button(
                "📊 运行收盘复盘", key="sl_run_review",
                use_container_width=True,
            )

        if run_decision_btn:
            _effective_prov = _prov if _prov != "rule" else "anthropic"
            _effective_key  = "" if _prov == "rule" else sl_api_key
            with st.spinner("扫描信号 → ML过滤 → AI投票 → 风控…"):
                try:
                    from modules.utils import load_stock_list, load_stock_names
                    symbols  = load_stock_list()
                    name_map = load_stock_names()
                except Exception:
                    symbols, name_map = [], {}
                try:
                    engine = DailyDecisionEngine(
                        capital=cfg.capital,
                        api_key=_effective_key,
                        provider=_effective_prov,
                        symbols=symbols,
                        name_map=name_map,
                    )
                    decisions = engine.run()
                    st.session_state["sl_last_decisions"] = decisions
                except Exception as _e:
                    st.error(f"决策失败: {_e}")
                    import traceback
                    st.code(traceback.format_exc())

        if run_review_btn:
            _effective_prov = _prov if _prov != "rule" else "anthropic"
            _effective_key  = "" if _prov == "rule" else sl_api_key
            with st.spinner("更新持仓价格 → 结算盈亏 → LLM复盘 → 参数进化…"):
                try:
                    report = run_daily_review(
                        api_key=_effective_key,
                        provider=_effective_prov,
                    )
                    st.session_state["sl_last_review"] = report
                except Exception as _e:
                    st.error(f"复盘失败: {_e}")
                    import traceback
                    st.code(traceback.format_exc())

        # ── 最新决策结果 ──────────────────────────────────────────
        decisions = st.session_state.get("sl_last_decisions", [])
        if decisions:
            open_d   = [d for d in decisions if d.get("action") == "OPEN"]
            reject_d = [d for d in decisions if d.get("action") == "REJECT"]
            st.markdown(f"**今日决策：✅ 开仓 {len(open_d)} 个 | ❌ 拒绝 {len(reject_d)} 个**")

            for d in open_d:
                with st.expander(
                    f"✅ {d['pair_name']} | {d['direction']} | 仓位¥{d['position_size']:,} "
                    f"| ML={d['ml_score']:.3f} | 置信度{d['confidence']}%",
                    expanded=False,
                ):
                    dc1, dc2, dc3 = st.columns(3)
                    dc1.metric("多头", d["direction_long"],
                               f"¥{d['entry_price']['long']:.3f}")
                    dc2.metric("空头", d["direction_short"],
                               f"¥{d['entry_price']['short']:.3f}")
                    dc3.metric("胜率评分", f"{d['confidence']}%",
                               f"Z={d['entry_zscore']}")

                    v = d.get("agent_votes", {})
                    st.caption(f"投票 {v.get('yes_count',0)}/5 | 加权分 {v.get('weighted_score',0):.3f}")
                    vote_rows = []
                    for av in v.get("detail", []):
                        vote_rows.append({
                            "代理": av["agent"],
                            "投票": "✅" if av["vote"] else "❌",
                            "置信度": f"{av.get('confidence',0):.0%}",
                            "理由": av.get("reason", "")[:60],
                        })
                    if vote_rows:
                        st.dataframe(pd.DataFrame(vote_rows), hide_index=True,
                                     use_container_width=True)

                    rm = d.get("risk_metrics", {})
                    st.caption(
                        f"止损 {d['stop_loss']} | 止盈 {d['take_profit']} | "
                        f"R/R={rm.get('rr_ratio',0):.2f} | 预估成本 {rm.get('est_cost_pct',0):.2%}"
                    )
                    st.info(d.get("reason", "")[:120])

            if reject_d:
                with st.expander(f"❌ 拒绝信号 ({len(reject_d)} 个)", expanded=False):
                    rj_rows = [{
                        "标的对": d["pair_name"],
                        "Z值": d["entry_zscore"],
                        "ML分": f"{d['ml_score']:.3f}",
                        "票数": f"{d['agent_votes'].get('yes_count',0)}/5",
                        "原因": d["reason"][:60],
                    } for d in reject_d]
                    st.dataframe(pd.DataFrame(rj_rows), hide_index=True,
                                 use_container_width=True)

        # ── 最新复盘报告 ──────────────────────────────────────────
        review = st.session_state.get("sl_last_review", {})
        if review:
            st.markdown("---")
            st.markdown("#### 📊 收盘复盘报告")
            rv1, rv2, rv3 = st.columns(3)
            ev = review.get("evolution", {})
            rv1.metric("平仓交易", review.get("closed_trades_count", 0))
            rv2.metric("新增经验", review.get("lessons_added", 0))
            rv3.metric("参数变更", len(ev.get("changes", {})))

            evo_stats = ev.get("stats", {})
            if evo_stats:
                s1, s2, s3 = st.columns(3)
                s1.metric("胜率", f"{evo_stats.get('win_rate',0):.0%}")
                s2.metric("均盈亏", f"{evo_stats.get('avg_pnl',0):+.2f}%")
                s3.metric("止损率", f"{evo_stats.get('stop_rate',0):.0%}")

            if ev.get("changes"):
                chg_rows = [{
                    "参数": k,
                    "原值": v["from"],
                    "新值": v["to"],
                    "原因": v.get("reason", ""),
                } for k, v in ev["changes"].items()]
                st.dataframe(pd.DataFrame(chg_rows), hide_index=True, use_container_width=True)
            else:
                st.success("参数无需调整")

            closed = review.get("closed_trades", [])
            if closed:
                with st.expander(f"平仓明细 ({len(closed)} 笔)", expanded=False):
                    for t in closed:
                        sign = "+" if t["pnl"] > 0 else ""
                        st.markdown(
                            f"**{t['pair']}** | pnl={sign}{t['pnl']:.2f}% | {t['reason']}"
                        )
                        rv_ = t.get("review", {})
                        if rv_:
                            st.caption(f"复盘: {rv_.get('main_reason','')[:80]}")

    # ── 当前持仓 ──────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📂 当前持仓")
    pos_list = get_open_positions()
    if pos_list:
        pos_df = pd.DataFrame(pos_list)[[
            "trade_id", "date_open", "pair_name", "direction",
            "entry_price_long", "entry_price_short",
            "size_long_cny", "stop_loss_pct", "take_profit_pct",
            "ml_score", "yes_votes",
        ]].rename(columns={
            "trade_id": "ID", "date_open": "开仓日", "pair_name": "标的对",
            "direction": "方向", "entry_price_long": "多头价",
            "entry_price_short": "空头价", "size_long_cny": "仓位(元)",
            "stop_loss_pct": "止损%", "take_profit_pct": "止盈%",
            "ml_score": "ML分", "yes_votes": "赞成票",
        })
        st.dataframe(pos_df, hide_index=True, use_container_width=True)
    else:
        st.info("暂无持仓")

    # ── 代理诊断 ──────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 🤖 代理准确率诊断")
    st.caption("📌 历史准确率基于实际存储的投票记录；新规则只影响未来投票，点击「新规则回放」可立即预览效果")

    diag_tab1, diag_tab2 = st.tabs(["📊 历史投票准确率", "🔁 新规则回放（当前规则模拟）"])

    with diag_tab1:
        diag = diagnose_agents(window=cfg.evolve_window)
        if diag:
            diag_rows = []
            for agent, info in diag.items():
                if isinstance(info, dict) and "accuracy" in info:
                    diag_rows.append({
                        "代理": agent,
                        "准确率": f"{info['accuracy']:.0%}",
                        "笔数": info.get("n_trades", 0),
                        "假阳性": info.get("false_positive", 0),
                        "假阴性": info.get("false_negative", 0),
                        "偏向": info.get("bias", ""),
                        "建议": info.get("recommendation", ""),
                    })
                else:
                    diag_rows.append({"代理": agent, "准确率": "N/A",
                                      "笔数": 0, "假阳性": 0, "假阴性": 0,
                                      "偏向": info.get("status",""), "建议": ""})
            st.dataframe(pd.DataFrame(diag_rows), hide_index=True, use_container_width=True)
        else:
            st.info("代理数据不足，请完成几笔交易后查看")

    with diag_tab2:
        st.caption("用当前规则对历史 closed_trades 的 features_json 重新推演，不修改数据库")
        if st.button("▶️ 运行新规则回放", key="sl_replay_btn", use_container_width=True):
            import json as _json
            from modules.llm_agents import _ALL_AGENTS
            from modules.hedge_system.daily_decision import _get_conn as _trades_conn

            _conn = _trades_conn()
            _closed = _conn.execute(
                "SELECT features_json, signal_type, pnl_pct FROM closed_trades "
                "WHERE features_json IS NOT NULL AND pnl_pct IS NOT NULL"
            ).fetchall()
            _conn.close()

            if not _closed:
                st.warning("暂无已平仓交易数据，无法回放")
            else:
                _stats = {a.name: {"tp":0,"fp":0,"tn":0,"fn":0} for a in _ALL_AGENTS}

                for _row in _closed:
                    try:
                        _feat = _json.loads(_row["features_json"])
                    except Exception:
                        continue
                    _outcome = 1 if (_row["pnl_pct"] or 0) > 0 else 0

                    class _S:
                        zscore          = _feat.get("zscore", 1.5)
                        corr_20d        = _feat.get("corr_20d", 0.5)
                        stock_vol       = _feat.get("stock_vol_20d", 0.25)
                        index_vol       = _feat.get("index_vol_20d", 0.18)
                        vol_ratio       = _feat.get("vol_ratio", stock_vol / max(index_vol, 1e-6))
                        avg_turnover_m  = _feat.get("turnover_m", 500)
                        liquidity_ok    = bool(_feat.get("liquidity_ok", 1))
                        spread_pct      = _feat.get("spread_pct", 3.0)
                        take_profit_pct = 0.04
                        stop_loss_pct   = 0.025
                        market_regime   = (
                            "high_vol"    if _feat.get("regime_high_vol")  else
                            "trending"    if _feat.get("regime_trending")  else
                            "low_vol"     if _feat.get("regime_low_vol")   else "oscillating"
                        )
                        signal_type = _row["signal_type"] or "strength_hedge"

                    _sig = _S()
                    for _agent in _ALL_AGENTS:
                        _v = _agent._rule_vote(_sig, {})
                        _vote = int(_v.vote)
                        if   _vote == 1 and _outcome == 1: _stats[_agent.name]["tp"] += 1
                        elif _vote == 1 and _outcome == 0: _stats[_agent.name]["fp"] += 1
                        elif _vote == 0 and _outcome == 0: _stats[_agent.name]["tn"] += 1
                        else:                               _stats[_agent.name]["fn"] += 1

                _replay_rows = []
                for _name, _s in _stats.items():
                    _total   = sum(_s.values())
                    _correct = _s["tp"] + _s["tn"]
                    _yes     = _s["tp"] + _s["fp"]
                    _acc     = _correct / _total if _total else 0
                    _yr      = _yes / _total if _total else 0
                    _bias = ("过度乐观" if _s["fp"] > _s["fn"] * 1.5 else
                             "过度保守" if _s["fn"] > _s["fp"] * 1.5 else "均衡")
                    _replay_rows.append({
                        "代理":   _name,
                        "准确率": f"{_acc:.0%}",
                        "赞成率": f"{_yr:.0%}",
                        "TP": _s["tp"], "FP": _s["fp"],
                        "TN": _s["tn"], "FN": _s["fn"],
                        "偏向":   _bias,
                    })
                st.dataframe(pd.DataFrame(_replay_rows), hide_index=True, use_container_width=True)
                st.success(f"回放完成，共 {len(_closed)} 笔历史交易")
                st.caption("TP=赞成且盈利 / FP=赞成但亏损 / TN=反对且亏损 / FN=反对但盈利")

    # ── API Key 管理 ──────────────────────────────────────────────
    st.divider()
    st.markdown("#### 🔑 API Key 管理")
    st.caption("Key 存储于独立 secrets.db，与业务数据隔离")
    ak_col1, ak_col2 = st.columns([2, 1])
    with ak_col1:
        _saved_keys = _sl_list_providers()
        if _saved_keys:
            _ak_rows = [{"服务商": r["provider"],
                         "末4位":  f"...{r['key_hint']}",
                         "更新时间": r["updated_at"]} for r in _saved_keys]
            st.dataframe(pd.DataFrame(_ak_rows), hide_index=True, use_container_width=True)
        else:
            st.info("暂无已保存的 API Key")
    with ak_col2:
        with st.form("sl_apikey_form"):
            _ak_prov = st.selectbox("服务商", ["anthropic", "openai"], key="sl_ak_prov")
            _ak_val  = st.text_input("API Key", type="password", key="sl_ak_val")
            if st.form_submit_button("💾 保存 Key", use_container_width=True):
                if _ak_val.strip():
                    _sl_set_api_key(_ak_prov, _ak_val.strip())
                    st.success(f"{_ak_prov} Key 已保存")
                    st.rerun()
                else:
                    st.warning("Key 不能为空")

    # ── 知识库 ────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📚 知识库 & 经验库")
    kb_col1, kb_col2 = st.columns([2, 1])
    with kb_col1:
        lessons = get_recent_lessons(n=10)
        if lessons:
            lesson_rows = [{
                "日期": l.get("date", ""),
                "分类": l.get("category", ""),
                "标题": l.get("title", ""),
                "影响": l.get("impact", ""),
                "置信度": f"{l.get('confidence', 0):.0%}",
            } for l in lessons]
            st.dataframe(pd.DataFrame(lesson_rows), hide_index=True, use_container_width=True)
        else:
            st.info("暂无经验记录，完成复盘后自动积累")
    with kb_col2:
        bl = get_blacklist()
        if bl:
            st.markdown("**黑名单**")
            for sym in sorted(bl):
                st.caption(f"🚫 {sym}")
        else:
            st.caption("黑名单为空")

        with st.form("sl_add_blacklist"):
            bl_sym    = st.text_input("加入黑名单（代码）", key="sl_bl_sym")
            bl_reason = st.text_input("原因", key="sl_bl_reason")
            if st.form_submit_button("➕ 添加"):
                if bl_sym:
                    add_blacklist(bl_sym.strip(), bl_reason.strip())
                    st.success(f"{bl_sym} 已加入黑名单")
                    st.rerun()

    # ── 历史复盘日志 ──────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📜 历史复盘日志")
    history = load_review_history(n=5)
    if history:
        for entry in history:
            with st.expander(
                f"{entry.get('date','')}  |  平仓 {entry.get('closed_trades_count',0)} 笔  |  "
                f"经验 +{entry.get('lessons_added',0)}  |  "
                f"参数变更 {len(entry.get('evolution',{}).get('changes',{}))} 项",
                expanded=False,
            ):
                st.json(entry)
    else:
        st.info("暂无历史复盘记录")

    # ── decision_today.json 查看器 ────────────────────────────────
    st.divider()
    st.markdown("#### 📄 当日决策文件")
    try:
        from modules.hedge_system.config import DECISION_FILE
        if DECISION_FILE.exists():
            decision_json = DECISION_FILE.read_text(encoding="utf-8")
            with st.expander("查看 decision_today.json", expanded=False):
                st.json(json.loads(decision_json))
            st.download_button(
                "📥 下载 decision_today.json",
                data=decision_json.encode("utf-8"),
                file_name="decision_today.json",
                mime="application/json",
                key="sl_dl_decision",
            )
        else:
            st.info("decision_today.json 不存在，请先运行盘前决策")
    except Exception as _e:
        st.warning(f"读取决策文件失败: {_e}")


# ══════════════════════════════════════════════════════════════════
# 页面：量化交易（低风险套利自动执行框架）
# ══════════════════════════════════════════════════════════════════

def _qt_engine_ctx():
    """
    获取或初始化量化交易引擎上下文（存于 session_state，仅初始化一次）。
    引擎在后台线程运行，Streamlit rerun 不会重置。
    """
    if "qt_ctx" in st.session_state:
        return st.session_state["qt_ctx"]

    import sys, os
    qt_path = os.path.join(os.path.dirname(__file__), "quant_trading")
    if qt_path not in sys.path:
        sys.path.insert(0, qt_path)

    try:
        import yaml
        from pathlib import Path
        cfg_path = Path(qt_path) / "config.yaml"
        if not cfg_path.exists():
            cfg_path = Path(qt_path) / "config.yaml.example"
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {"mode": "simulation", "capital": {"total": 500000}}

    try:
        from db.database import init_db
        import os as _os
        _os.makedirs("quant_trading/data", exist_ok=True)
        init_db({"type": "sqlite", "path": "quant_trading/data/trading.db"})

        from gateway.mock_broker import MockBroker
        from data.market_data import MarketDataManager
        from risk.risk_manager import RiskManager
        from execution.order_manager import OrderManager
        from execution.execution_engine import ExecutionEngine
        from analytics.pnl_tracker import PnLTracker
        from analytics.attribution import AttributionEngine
        from analytics.loss_analyzer import LossAnalyzer
        from ai.ai_optimizer import AIOptimizer

        capital = cfg.get("capital", {}).get("total", 500000)
        broker  = MockBroker(initial_cash=capital)
        broker.login()

        market_data = MarketDataManager(interval=5)
        risk        = RiskManager(cfg, broker, market_data)
        om          = OrderManager(broker)
        engine      = ExecutionEngine(om, risk)
        engine.start()

        strategies = {}
        strat_cfgs = cfg.get("strategies", {})

        from strategies.strategy_cash_etf import CashETFStrategy
        from strategies.strategy_cross_border_etf import CrossBorderETFStrategy
        from strategies.strategy_cb_arbitrage import CBArbitrageStrategy
        from strategies.strategy_repo import RepoStrategy

        for name, cls in [
            ("cash_etf", CashETFStrategy),
            ("cross_border_etf", CrossBorderETFStrategy),
            ("cb_arbitrage", CBArbitrageStrategy),
            ("repo", RepoStrategy),
        ]:
            scfg = strat_cfgs.get(name, {})
            strategies[name] = cls(scfg, broker, market_data)

        pnl  = PnLTracker(broker, capital)
        attr = AttributionEngine()
        loss = LossAnalyzer(cfg, broker)
        ai_o = AIOptimizer(cfg, pnl, loss, strategies)

        class _Ctx:
            pass
        ctx = _Ctx()
        ctx.broker = broker; ctx.market_data = market_data
        ctx.strategies = strategies; ctx.risk_manager = risk
        ctx.order_manager = om; ctx.pnl_tracker = pnl
        ctx.attribution = attr; ctx.loss_analyzer = loss
        ctx.ai_optimizer = ai_o; ctx.cfg = cfg
        ctx.error = None

    except Exception as e:
        class _Ctx:
            pass
        ctx = _Ctx()
        ctx.error = str(e)

    st.session_state["qt_ctx"] = ctx
    return ctx


def page_quant_trading():
    st.markdown("## 💹 量化交易 — 低风险套利自动执行")
    st.caption("场内货基 · 跨境ETF · 可转债 · 国债逆回购 | 首创证券对接 | 仅做低风险套利，无杠杆，不做空")

    ctx = _qt_engine_ctx()

    if hasattr(ctx, "error") and ctx.error:
        st.error(f"引擎初始化失败：{ctx.error}")
        st.info("请确认 `quant_trading/` 目录存在，并已安装依赖（`pip install -r quant_trading/requirements.txt`）")
        if st.button("重试初始化"):
            st.session_state.pop("qt_ctx", None)
            st.rerun()
        return

    tab_dash, tab_pos, tab_strat, tab_order, tab_pnl, tab_loss, tab_ai, tab_bt = st.tabs([
        "🖥️ 控制台", "📦 持仓资金", "⚙️ 策略管理",
        "📋 委托成交", "📈 损益分析", "🔍 损失归因",
        "🤖 AI优化", "🔁 回测",
    ])

    # ── Tab 0: 控制台 ──────────────────────────────────────────
    with tab_dash:
        _qt_tab_dashboard(ctx)

    # ── Tab 1: 持仓资金 ────────────────────────────────────────
    with tab_pos:
        _qt_tab_positions(ctx)

    # ── Tab 2: 策略管理 ────────────────────────────────────────
    with tab_strat:
        _qt_tab_strategies(ctx)

    # ── Tab 3: 委托成交 ────────────────────────────────────────
    with tab_order:
        _qt_tab_orders(ctx)

    # ── Tab 4: 损益分析 ────────────────────────────────────────
    with tab_pnl:
        _qt_tab_pnl(ctx)

    # ── Tab 5: 损失归因 ────────────────────────────────────────
    with tab_loss:
        _qt_tab_loss(ctx)

    # ── Tab 6: AI 优化 ─────────────────────────────────────────
    with tab_ai:
        _qt_tab_ai(ctx)

    # ── Tab 7: 回测 ────────────────────────────────────────────
    with tab_bt:
        _qt_tab_backtest(ctx)


# ── 控制台 ────────────────────────────────────────────────────────
def _qt_tab_dashboard(ctx):
    summary = ctx.pnl_tracker.get_summary()
    balance = ctx.broker.get_balance()

    c1, c2, c3, c4 = st.columns(4)
    pnl_delta = f"{summary['cum_pnl_pct']:+.3f}%"
    c1.metric("总资产", f"¥{summary['total_asset']:,.0f}",
              delta=pnl_delta, delta_color="normal")
    c2.metric("累计盈亏", f"¥{summary['cum_pnl']:+,.2f}",
              delta=f"年化{summary['annual_return_pct']:+.1f}%")
    c3.metric("最大回撤", f"{summary['max_drawdown_pct']:.2f}%",
              delta=f"胜率 {summary['win_rate_pct']:.1f}%", delta_color="inverse")
    c4.metric("资金利用率", f"{summary['capital_utilization']:.1f}%",
              delta=f"成交{summary['total_trades']}笔")

    st.divider()

    col_mode, col_risk, col_info = st.columns([1, 1, 2])
    with col_mode:
        st.markdown("**运行模式**")
        mode = ctx.cfg.get("mode", "simulation")
        st.markdown(f"{'🟡 仿真' if mode=='simulation' else '🔴 实盘' if mode=='live' else '⚪ 回测'}")
        if mode == "simulation":
            st.caption("Mock券商 — 不会真实下单")
        elif mode == "live":
            st.caption("⚠️ 首创证券实盘模式")

    with col_risk:
        st.markdown("**风控状态**")
        halted = getattr(ctx.risk_manager, "_halted", False)
        if halted:
            st.error("🚨 熔断中")
            if st.button("手动解除熔断", key="qt_resume"):
                ctx.risk_manager.resume()
                st.rerun()
        else:
            st.success("✅ 正常")
        daily_pnl = getattr(ctx.risk_manager, "_daily_pnl", 0)
        st.caption(f"当日P&L: ¥{daily_pnl:+.2f}")

    with col_info:
        st.markdown("**策略状态**")
        rows = []
        for name, strat in ctx.strategies.items():
            rows.append({"策略": name, "状态": "运行" if strat.is_enabled else "停止"})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=160)

    # 实时行情快照
    st.divider()
    st.markdown("**行情快照**（每5秒自动更新）")
    all_symbols = []
    for s in ctx.strategies.values():
        syms = s.cfg.get("symbols", [])
        if isinstance(syms, list):
            all_symbols += syms
        for t in s.cfg.get("targets", []):
            if "etf_code" in t:
                all_symbols.append(t["etf_code"])
    all_symbols = list(dict.fromkeys(all_symbols))[:12]

    if all_symbols:
        try:
            from data.data_source import get_quotes_batch
            quotes = get_quotes_batch(all_symbols, ttl=5)
            rows = []
            for sym in all_symbols:
                q = quotes.get(sym, {})
                if q:
                    chg = q.get("price", 0) / q.get("prev_close", 1) - 1 if q.get("prev_close") else 0
                    rows.append({
                        "代码": sym, "名称": q.get("name", ""), "现价": q.get("price", 0),
                        "涨跌%": round(chg * 100, 3), "成交额(万)": round(q.get("amount", 0) / 10000, 0),
                    })
            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df.style.map(
                    lambda v: "color:#00C851" if isinstance(v, float) and v > 0
                    else "color:#FF4444" if isinstance(v, float) and v < 0 else "",
                    subset=["涨跌%"]
                ), use_container_width=True, hide_index=True, height=200)
        except Exception as e:
            st.caption(f"行情获取失败：{e}")
    else:
        st.caption("请在策略配置中启用至少一个策略")


# ── 持仓资金 ──────────────────────────────────────────────────────
def _qt_tab_positions(ctx):
    balance = ctx.broker.get_balance()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总资产", f"¥{balance.total_asset:,.2f}")
    c2.metric("可用现金", f"¥{balance.cash:,.2f}")
    c3.metric("持仓市值", f"¥{balance.market_value:,.2f}")
    c4.metric("冻结资金", f"¥{balance.frozen:,.2f}")

    st.divider()
    positions = ctx.broker.get_positions()
    if not positions:
        st.info("当前无持仓")
        return

    rows = [{
        "代码": p.symbol, "名称": p.name,
        "持有数量": p.qty, "可卖数量": p.available_qty,
        "成本价": round(p.cost_price, 4), "现价": round(p.market_price, 4),
        "市值(元)": round(p.market_value, 2),
        "浮动盈亏": round(p.unrealized_pnl, 2),
    } for p in positions]
    df = pd.DataFrame(rows)
    st.dataframe(df.style.map(
        lambda v: "color:#00C851" if isinstance(v, float) and v > 0
        else "color:#FF4444" if isinstance(v, float) and v < 0 else "",
        subset=["浮动盈亏"]
    ), use_container_width=True, hide_index=True)


# ── 策略管理 ──────────────────────────────────────────────────────
def _qt_tab_strategies(ctx):
    st.markdown("#### 策略启停与参数调整")
    st.caption("参数修改后立即生效（不重启引擎）。实盘模式修改参数需谨慎。")

    strat_names = list(ctx.strategies.keys())
    sel = st.selectbox("选择策略", strat_names, key="qt_sel_strat")
    strat = ctx.strategies[sel]

    c1, c2 = st.columns([1, 4])
    with c1:
        if strat.is_enabled:
            if st.button("⏹ 停止策略", key="qt_stop_strat", type="secondary"):
                strat.stop()
                st.rerun()
        else:
            if st.button("▶ 启动策略", key="qt_start_strat", type="primary"):
                strat.start()
                st.rerun()
    with c2:
        st.markdown(f"状态：{'🟢 运行中' if strat.is_enabled else '⚪ 已停止'}")

    st.divider()
    st.markdown("**当前参数（JSON 可编辑）**")
    import json
    default_cfg = json.dumps(strat.cfg, ensure_ascii=False, indent=2, default=str)
    new_cfg_str = st.text_area("参数", value=default_cfg, height=280, key=f"qt_cfg_{sel}")
    if st.button("💾 应用参数", key="qt_apply_params"):
        try:
            new_cfg = json.loads(new_cfg_str)
            strat.update_params(new_cfg)
            st.success("参数已更新")
        except Exception as e:
            st.error(f"JSON 解析失败：{e}")

    st.divider()
    st.markdown("**策略说明**")
    _descs = {
        "cash_etf":         "场内货币基金套利：节假日前/月末买入，计多日利息后卖出；常规日监控折价机会",
        "cross_border_etf": "跨境ETF折溢价：场内价相对IOPV偏离超阈值时申购/赎回套利",
        "cb_arbitrage":     "可转债折价转股：转债市价<转股价值时买入→转股→卖出正股",
        "repo":             "国债逆回购：月末/季末/节前尾盘买入GC001/R-001，获取短期高利率",
    }
    st.info(_descs.get(sel, ""))


# ── 委托成交 ──────────────────────────────────────────────────────
def _qt_tab_orders(ctx):
    import json as _json
    from db.database import get_session
    from db.models import Order, Trade

    t_orders, t_trades = st.tabs(["委托记录", "成交记录"])

    with t_orders:
        with get_session() as s:
            rows = s.query(Order).order_by(Order.created_at.desc()).limit(100).all()
        if not rows:
            st.info("暂无委托记录")
        else:
            df = pd.DataFrame([{
                "时间": str(r.created_at)[:16], "策略": r.strategy,
                "代码": r.symbol, "方向": r.side, "价格": r.price,
                "数量": r.qty, "成交量": r.filled_qty, "状态": r.status,
                "滑点": r.slippage, "手续费": r.fee,
            } for r in rows])
            st.dataframe(df, use_container_width=True, hide_index=True, height=400)

    with t_trades:
        with get_session() as s:
            rows = s.query(Trade).order_by(Trade.traded_at.desc()).limit(200).all()
        if not rows:
            st.info("暂无成交记录")
        else:
            df = pd.DataFrame([{
                "时间": str(r.traded_at)[:16], "策略": r.strategy,
                "代码": r.symbol, "方向": r.side,
                "数量": r.qty, "价格": r.price,
                "金额": round(r.amount or 0, 2), "手续费": round(r.fee or 0, 4),
            } for r in rows])
            st.dataframe(df, use_container_width=True, hide_index=True, height=400)


# ── 损益分析 ──────────────────────────────────────────────────────
def _qt_tab_pnl(ctx):
    period = st.radio("统计周期", ["day", "week", "month", "all"],
                      format_func=lambda x: {"day":"今日","week":"本周","month":"本月","all":"全部"}[x],
                      horizontal=True, key="qt_pnl_period")
    data = ctx.pnl_tracker.get_period_pnl(period)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("净盈亏", f"¥{data['net_pnl']:+,.2f}")
    c2.metric("毛盈亏", f"¥{data['pnl']:+,.2f}")
    c3.metric("手续费", f"¥{data['fee']:,.4f}")
    c4.metric("成交额", f"¥{data['turnover']:,.0f}")

    st.divider()
    # 各策略拆分
    st.markdown("**策略贡献**")
    breakdown = ctx.pnl_tracker.get_strategy_breakdown(
        days={"day":1,"week":7,"month":30,"all":3650}[period]
    )
    if breakdown:
        df = pd.DataFrame(breakdown).rename(columns={
            "strategy":"策略","pnl":"盈亏(元)","fee":"手续费","turnover":"成交额","trades":"笔数"
        })
        st.dataframe(df.style.map(
            lambda v: "color:#00C851" if isinstance(v, float) and v > 0
            else "color:#FF4444" if isinstance(v, float) and v < 0 else "",
            subset=["盈亏(元)"]
        ), use_container_width=True, hide_index=True)

    # 归因图
    st.divider()
    st.markdown("**收益归因**")
    try:
        attr_data = ctx.attribution.get_attribution()
        by_src = attr_data.get("by_source", {})
        if by_src:
            import plotly.graph_objects as go
            labels = list(by_src.keys())
            values = [abs(v) for v in by_src.values()]
            colors = ["#4fc3f7" if v >= 0 else "#FF4444"
                      for v in by_src.values()]
            fig = go.Figure(go.Pie(labels=labels, values=values,
                                   marker_colors=colors, hole=0.4))
            fig.update_layout(
                paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                font_color="#e0e0e0", height=280, margin=dict(l=20,r=20,t=20,b=20)
            )
            st.plotly_chart(fig, use_container_width=True, key="qt_attr_pie")
    except Exception:
        st.caption("归因数据不足")


# ── 损失归因 ──────────────────────────────────────────────────────
def _qt_tab_loss(ctx):
    st.markdown("#### 今日损失分析报告")
    st.caption("统计6类损失：滑点 · 未成交机会 · 数据延迟 · 手续费 · 资金闲置 · 策略失效")

    if st.button("🔄 生成今日损失报告", key="qt_gen_loss", type="primary"):
        with st.spinner("分析中…"):
            try:
                report = ctx.loss_analyzer.run_daily_analysis()
                st.session_state["qt_loss_report"] = report
            except Exception as e:
                st.error(f"生成失败：{e}")

    report = st.session_state.get("qt_loss_report")
    if not report:
        st.info("点击上方按钮生成报告")
        return

    st.metric("今日总损失", f"¥{report.get('total_loss_cny', 0):.4f}")
    st.caption(report.get("summary", ""))
    st.divider()

    losses = report.get("losses", {})
    loss_labels = {
        "slippage":           "① 滑点损失",
        "missed_opportunity": "② 未成交机会损失",
        "data_delay":         "③ 数据延迟损失",
        "fee":                "④ 手续费/规费",
        "idle_capital":       "⑤ 资金闲置损失",
        "strategy_fail":      "⑥ 策略失效损失",
    }
    rows = []
    for key, label in loss_labels.items():
        data = losses.get(key, {})
        amt  = data.get("amount_cny", 0)
        rows.append({
            "损失类型": label,
            "金额(元)": round(amt, 4),
            "备注": data.get("note", data.get("fee_rate_bps", "")),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    with st.expander("📄 完整 JSON 报告"):
        import json
        st.code(json.dumps(report, ensure_ascii=False, indent=2, default=str))


# ── AI 优化 ────────────────────────────────────────────────────────
def _qt_tab_ai(ctx):
    st.markdown("#### AI 策略优化建议")
    st.caption("基于历史收益、损失归因、策略参数，由 AI（Claude/OpenAI/规则引擎）生成建议")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🧠 参数优化建议", key="qt_ai_param", use_container_width=True):
            with st.spinner("AI 分析中…"):
                try:
                    result = ctx.ai_optimizer.get_param_suggest()
                    st.session_state["qt_ai_param_result"] = result
                except Exception as e:
                    st.error(f"AI 调用失败：{e}")
    with col2:
        if st.button("⚖️ 权重调整建议", key="qt_ai_weight", use_container_width=True):
            with st.spinner("AI 分析中…"):
                try:
                    result = ctx.ai_optimizer.get_strategy_weight()
                    st.session_state["qt_ai_weight_result"] = result
                except Exception as e:
                    st.error(f"AI 调用失败：{e}")
    with col3:
        if st.button("🔀 策略开关建议", key="qt_ai_switch", use_container_width=True):
            with st.spinner("AI 分析中…"):
                try:
                    result = ctx.ai_optimizer.get_switch_suggest()
                    st.session_state["qt_ai_switch_result"] = result
                except Exception as e:
                    st.error(f"AI 调用失败：{e}")

    # 展示建议
    for key, title in [
        ("qt_ai_param_result", "参数优化建议"),
        ("qt_ai_weight_result", "权重调整建议"),
        ("qt_ai_switch_result", "策略开关建议"),
    ]:
        result = st.session_state.get(key)
        if not result:
            continue
        st.divider()
        st.markdown(f"**{title}**")
        if isinstance(result, dict) and result:
            for strategy, params in result.items():
                if isinstance(params, dict):
                    with st.expander(f"📌 {strategy}", expanded=True):
                        import json
                        st.json(params)
        else:
            st.caption("暂无建议（数据不足或 AI Key 未配置）")

    # 待审批建议
    st.divider()
    st.markdown("**待审批建议列表**")
    pending = ctx.ai_optimizer.get_pending_suggestions()
    if not pending:
        st.caption("暂无待审批建议")
    else:
        for sug in pending[:10]:
            with st.expander(f"[{sug['date']}] {sug['strategy']} · {sug['param_key']}", expanded=False):
                st.write(f"**从** `{sug['from']}` **→** `{sug['to']}`")
                st.caption(sug.get("reason", ""))
                if st.button("✅ 应用此建议", key=f"qt_apply_{sug['id']}"):
                    ok = ctx.ai_optimizer.apply_suggestion(sug["id"])
                    st.success("已应用" if ok else "应用失败")
                    st.rerun()


# ── 回测 ──────────────────────────────────────────────────────────
def _qt_tab_backtest(ctx):
    st.markdown("#### 历史回测")
    st.caption("使用 Mock 券商回放历史行情，评估策略表现")

    c1, c2, c3 = st.columns(3)
    with c1:
        bt_start = st.date_input("开始日期", value=pd.Timestamp.now() - pd.Timedelta(days=90),
                                  key="qt_bt_start")
    with c2:
        bt_end = st.date_input("结束日期", value=pd.Timestamp.now(), key="qt_bt_end")
    with c3:
        bt_capital = st.number_input("初始资金", value=500000, step=10000, key="qt_bt_capital")

    active_strats = [name for name, s in ctx.strategies.items() if s.is_enabled]
    sel_strats = st.multiselect("回测策略", list(ctx.strategies.keys()),
                                 default=active_strats[:2], key="qt_bt_strats")

    if st.button("🚀 开始回测", key="qt_run_bt", type="primary"):
        with st.spinner("回测中，正在拉取历史数据…"):
            try:
                import sys, os
                qt_path = os.path.join(os.path.dirname(__file__), "quant_trading")
                if qt_path not in sys.path:
                    sys.path.insert(0, qt_path)

                from backtest.backtester import Backtester
                from strategies.strategy_cash_etf import CashETFStrategy
                from strategies.strategy_cross_border_etf import CrossBorderETFStrategy
                from strategies.strategy_cb_arbitrage import CBArbitrageStrategy
                from strategies.strategy_repo import RepoStrategy

                name_to_cls = {
                    "cash_etf": CashETFStrategy,
                    "cross_border_etf": CrossBorderETFStrategy,
                    "cb_arbitrage": CBArbitrageStrategy,
                    "repo": RepoStrategy,
                }
                cls_list = [name_to_cls[n] for n in sel_strats if n in name_to_cls]

                bt = Backtester(
                    cfg=ctx.cfg,
                    strategy_classes=cls_list,
                    start=str(bt_start),
                    end=str(bt_end),
                    initial_cash=bt_capital,
                )
                result = bt.run()
                st.session_state["qt_bt_result"] = result
            except Exception as e:
                st.error(f"回测失败：{e}")
                import traceback
                st.code(traceback.format_exc())

    result = st.session_state.get("qt_bt_result")
    if not result:
        return

    summary = result.summary()
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    pnl_delta = f"{summary['total_pnl'] / bt_capital * 100:+.2f}%"
    c1.metric("总盈亏", f"¥{summary['total_pnl']:+,.2f}", delta=pnl_delta)
    c2.metric("年化收益", f"{summary['annual_return']:+.2f}%")
    c3.metric("最大回撤", f"{summary['max_drawdown']:.2f}%", delta_color="inverse")
    c4.metric("胜率 / 笔数", f"{summary['win_rate']:.1f}% / {summary['trade_count']}笔")
    c5, c6 = st.columns(2)
    c5.metric("夏普比率", f"{summary['sharpe']:.3f}")

    if result.daily_equity:
        import plotly.graph_objects as go
        df_eq = pd.DataFrame(result.daily_equity)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_eq["date"], y=df_eq["equity"],
                                  name="净值", line=dict(color="#4fc3f7", width=2)))
        fig.update_layout(
            paper_bgcolor="#0f1117", plot_bgcolor="#1e2130",
            font_color="#e0e0e0", height=320,
            xaxis=dict(gridcolor="#2d3250"), yaxis=dict(gridcolor="#2d3250"),
            margin=dict(l=40, r=20, t=30, b=30),
            title="资金曲线",
        )
        st.plotly_chart(fig, use_container_width=True, key="qt_bt_curve")


# ══════════════════════════════════════════════════════════════════
# 页面：回测模块
# ══════════════════════════════════════════════════════════════════

def page_backtest():
    st.markdown("## 策略回测")

    cache  = st.session_state.get("cache", {})
    stocks = [s for s in st.session_state["stocks"] if s in cache and not cache[s]["df"].empty]

    if not stocks:
        st.warning("请先加载股票数据")
        return

    tab_strategy, tab_ml1d, tab_batch = st.tabs(
        ["📈 技术策略回测", "🤖 明日涨超2%信号回测", "📊 批量回测汇总"]
    )

    with tab_ml1d:
        _page_backtest_ml1d(stocks, cache)

    with tab_strategy:
        _page_backtest_strategy(stocks, cache)

    with tab_batch:
        _page_backtest_batch(stocks, cache)


def _page_backtest_ml1d(stocks, cache):
    """明日涨超2%概率模型回测（含组合策略对比）"""
    from modules.backtest import backtest_next_day_signal, backtest_adaptive_signal

    name_map = load_stock_names()

    # 策略模式选择
    mode = st.radio("回测模式", ["🔢 固定1日持有", "🧠 组合策略（行情过滤+动态持有）"],
                    horizontal=True, key="ml1d_mode")

    col1, col2, col3 = st.columns([3, 2, 2])
    with col1:
        sym = st.selectbox("选择股票", stocks, key="ml1d_sym",
                           format_func=lambda s: f"{name_map.get(s, s)}（{s}）")
    with col2:
        threshold = st.slider("建仓阈值", 0.50, 0.80, 0.55, 0.01, key="ml1d_thresh", format="%.2f")
    with col3:
        st.markdown("")
        st.markdown("")
        run_bt = st.button("开始回测", type="primary", key="run_ml1d_bt", use_container_width=True)

    if mode == "🧠 组合策略（行情过滤+动态持有）":
        c1, c2, c3 = st.columns(3)
        with c1:
            exit_thr = st.slider("离场阈值（低于此值卖出）", 0.40, 0.55, 0.48, 0.01,
                                 key="ml1d_exit", format="%.2f")
        with c2:
            bull_pct = st.slider("牛市过滤（20日涨幅超过此值不入场）", 0.03, 0.20, 0.08, 0.01,
                                 key="ml1d_bull", format="%.0%%")
        with c3:
            sl_pct = st.slider("止损比例", 0.02, 0.10, 0.04, 0.01,
                               key="ml1d_sl", format="%.0%%")
        tp_pct = st.slider("止盈比例", 0.03, 0.20, 0.08, 0.01,
                           key="ml1d_tp", format="%.0%%", label_visibility="collapsed")
        st.caption(f"策略：概率≥{threshold:.2f}且近20日涨幅<{bull_pct:.0%}时入场 → 持仓期间每日重判，概率<{exit_thr:.2f}或触发止盈{tp_pct:.0%}/止损{sl_pct:.0%}时离场")
    else:
        exit_thr = bull_pct = sl_pct = tp_pct = None
        st.caption("策略：当日收盘前模型概率 ≥ 阈值 → 买入，次日收盘卖出（持有1天）。评估区间为 OOS 测试集（后20%数据）。")

    if not run_bt:
        ml = (cache.get(sym) or {}).get("ml") or {}
        acc1d = ml.get("acc_1d")
        ndp   = ml.get("next_day_up_prob")
        c1, c2 = st.columns(2)
        c1.metric("当前明日涨超2%概率", f"{ndp:.1f}%" if ndp is not None else "—")
        c2.metric("模型 OOS AUC", f"{acc1d:.4f}" if acc1d else "—")
        st.info("设置阈值后点击「开始回测」查看信号历史表现")
        return

    df = cache[sym]["df"]
    gdata = st.session_state.get("global_data", {})
    macro = _build_macro_data(sym, gdata)

    with st.spinner("正在计算历史信号..."):
        if mode == "🧠 组合策略（行情过滤+动态持有）":
            result = backtest_adaptive_signal(
                sym, df, entry_threshold=threshold,
                exit_threshold=exit_thr, bull_filter_pct=bull_pct,
                stop_loss_pct=sl_pct, take_profit_pct=tp_pct,
                macro_data=macro,
            )
        else:
            result = backtest_next_day_signal(sym, df, threshold=threshold, macro_data=macro)

    if not result.get("success"):
        st.error(f"回测失败：{result.get('message', '')}")
        return

    metrics   = result["metrics"]
    trades    = result["trades"]
    eq_curve  = result["equity_curve"]
    bh_return = result["buy_hold_return"]
    is_adaptive = mode == "🧠 组合策略（行情过滤+动态持有）"

    # ── 绩效卡片 ──────────────────────────────────────────────────
    st.subheader(f"OOS 绩效  {result['oos_start']} → {result['oos_end']}")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    delta_str = f"{'↑' if metrics['total_return'] > bh_return else '↓'} vs 持有{bh_return:+.1f}%"
    c1.metric("策略总收益",   fmt_pct(metrics["total_return"]), delta=delta_str)
    c2.metric("买入持有收益", fmt_pct(bh_return))
    c3.metric("胜率",         f"{metrics['win_rate']}%")
    c4.metric("平均盈利",     fmt_pct(metrics["avg_win_pct"]))
    c5.metric("平均亏损",     fmt_pct(metrics["avg_loss_pct"]))
    c6.metric("最大回撤",     f"-{metrics['max_drawdown']}%")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("交易次数",  metrics["total_trades"])
    if is_adaptive:
        c2.metric("平均持有天数", f"{metrics.get('avg_hold_days', 0):.1f}天")
        c3.metric("牛市过滤天数", metrics.get("bull_filtered", 0))
    else:
        c2.metric("信号触发率", f"{metrics.get('signal_rate', 0)}%")
        c3.metric("平均概率",   f"{metrics.get('avg_prob', 0):.3f}")
    c4.metric("夏普比率",  metrics["sharpe_ratio"])

    st.divider()

    # ── 净值曲线 ──────────────────────────────────────────────────
    if not eq_curve.empty:
        df_close = cache[sym]["df"]["close"].reindex(eq_curve.index)
        bh_curve = 100_000.0 * df_close / df_close.iloc[0]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eq_curve.index, y=eq_curve.values,
            mode="lines", name="ML信号策略",
            line=dict(color="#00C851", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=bh_curve.index, y=bh_curve.values,
            mode="lines", name="买入持有",
            line=dict(color="#888", width=1.5, dash="dash"),
        ))
        # 标出买入点
        if trades:
            entry_dates  = [pd.Timestamp(t["entry_date"]) for t in trades]
            entry_prices = [eq_curve.reindex([d]).iloc[0] if d in eq_curve.index else None
                            for d in entry_dates]
            valid = [(d, p) for d, p in zip(entry_dates, entry_prices) if p is not None]
            if valid:
                vd, vp = zip(*valid)
                fig.add_trace(go.Scatter(
                    x=list(vd), y=list(vp),
                    mode="markers", name="买入信号",
                    marker=dict(color="#FFBB33", size=7, symbol="triangle-up"),
                ))
        fig = _dark_layout(fig, "净值曲线 vs 买入持有（OOS 测试集）", height=380)
        st.plotly_chart(fig, use_container_width=True, key="pc_18")

    # ── 预测概率分布 ──────────────────────────────────────────────
    prob_s = result.get("prob_series")
    if prob_s is not None and not prob_s.empty:
        oos_prob = prob_s.iloc[int(len(prob_s) * 0.80):]
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=oos_prob.values, nbinsx=40,
            name="预测概率分布",
            marker_color="#33B5E5", opacity=0.7,
        ))
        fig2.add_vline(x=threshold, line_color="#FFBB33",
                       annotation_text=f"阈值={threshold:.2f}", line_dash="dash")
        fig2 = _dark_layout(fig2, "OOS 明日涨超2%预测概率分布", height=280)
        st.plotly_chart(fig2, use_container_width=True, key="pc_19")

    # ── 交易记录 ──────────────────────────────────────────────────
    if trades:
        st.subheader(f"交易记录（共{len(trades)}笔）")
        if is_adaptive:
            tdf = pd.DataFrame([{
                "买入日":   t["entry_date"],
                "买入价":   t["entry_price"],
                "卖出日":   t["exit_date"],
                "卖出价":   t["exit_price"],
                "持有天":   t.get("hold_days", 1),
                "买入概率": t.get("prob_entry", t.get("prob", 0)),
                "卖出概率": t.get("prob_exit") or "—",
                "收益率%":  t["ret_pct"],
                "退出原因": t.get("exit_reason", "—"),
                "结果":     "✅" if t["win"] else "❌",
            } for t in trades])
        else:
            tdf = pd.DataFrame([{
                "买入日":   t["entry_date"],
                "买入价":   t["entry_price"],
                "卖出日":   t["exit_date"],
                "卖出价":   t["exit_price"],
                "模型概率": t["prob"],
                "收益率%":  t["ret_pct"],
                "收益额":   t["profit_amount"],
                "结果":     "✅" if t["win"] else "❌",
            } for t in trades])
        st.dataframe(
            tdf, use_container_width=True, hide_index=True, height=350,
            column_config={
                "买入价":   st.column_config.NumberColumn("买入价",   format="%.2f"),
                "卖出价":   st.column_config.NumberColumn("卖出价",   format="%.2f"),
                "买入概率": st.column_config.NumberColumn("买入概率", format="%.3f"),
                "模型概率": st.column_config.NumberColumn("模型概率", format="%.3f"),
                "收益率%":  st.column_config.NumberColumn("收益率%",  format="%.2f%%"),
                "收益额":   st.column_config.NumberColumn("收益额",   format="%.2f"),
            },
        )
        excel_data = export_excel({
            "绩效摘要": pd.DataFrame([metrics]),
            "交易记录": tdf,
            "净值曲线": pd.DataFrame({"净值": eq_curve.values}, index=eq_curve.index),
        })
        st.download_button(
            "导出回测报告(Excel)", excel_data,
            file_name=f"{sym}_ml1d_backtest_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def _page_backtest_strategy(stocks, cache):
    """原技术策略回测"""
    col1, col2, col3 = st.columns(3)
    with col1:
        sym = st.selectbox("选择股票", stocks, key="bt_sym")
    with col2:
        bt_period = st.selectbox("回测时间范围", ["1个月", "3个月", "6个月", "全部数据"])
    with col3:
        st.markdown("")
        st.markdown("")
        run_bt = st.button("开始回测", type="primary", use_container_width=True)

    if not run_bt:
        st.info("选择股票和时间范围后，点击「开始回测」")
        return

    df     = cache[sym]["df"]
    params = st.session_state["params"]

    # 计算日期范围
    end_date  = df.index[-1]
    delta_map = {"1个月": 30, "3个月": 90, "6个月": 180, "全部数据": None}
    delta     = delta_map[bt_period]
    start_date = (end_date - timedelta(days=delta)).strftime("%Y-%m-%d") if delta else None

    with st.spinner("回测中，请稍候..."):
        result = run_backtest(df, params, start_date=start_date)

    if not result.get("success"):
        st.error(f"回测失败：{result.get('message','')}")
        return

    try:
        _db.insert_backtest_result(sym, result, params,
                                   st.session_state.get("interval_label", "日线"))
    except Exception as _db_err:
        logger.debug(f"回测结果写入 DB 失败: {_db_err}")

    metrics      = result["metrics"]
    trades       = result["trades"]
    equity_curve = result["equity_curve"]
    bh_return    = result["buy_hold_return"]

    # ── 绩效指标卡片 ──────────────────────────────────────────────
    st.subheader("回测绩效摘要")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("总收益率",   fmt_pct(metrics["total_return"]),
               delta="优于持有" if metrics["total_return"] > bh_return else "劣于持有")
    c2.metric("买入持有收益", fmt_pct(bh_return))
    c3.metric("胜率",       f"{metrics['win_rate']}%")
    c4.metric("最大回撤",   f"-{metrics['max_drawdown']}%")
    c5.metric("夏普比率",   metrics["sharpe_ratio"])
    c6.metric("盈亏比",     metrics["profit_factor"])

    c1, c2, c3 = st.columns(3)
    c1.metric("总交易次数", metrics["total_trades"])
    c2.metric("平均盈利",   fmt_pct(metrics["avg_profit"]))
    c3.metric("平均亏损",   fmt_pct(metrics["avg_loss"]))

    st.divider()

    # ── 净值曲线 vs 买入持有 ──────────────────────────────────────
    st.subheader("净值曲线对比")

    init_val = 100_000.0
    bh_values = df.loc[equity_curve.index, "close"]
    bh_curve  = init_val * bh_values / bh_values.iloc[0]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity_curve.index, y=equity_curve.values,
        mode="lines", name="策略净值",
        line=dict(color="#33B5E5", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=bh_curve.index, y=bh_curve.values,
        mode="lines", name="买入持有",
        line=dict(color="#888", width=1.5, dash="dash"),
    ))
    fig = _dark_layout(fig, "策略净值 vs 买入持有", height=380)
    st.plotly_chart(fig, use_container_width=True, key="pc_20")

    # ── 交易记录 ──────────────────────────────────────────────────
    if trades:
        st.subheader(f"交易记录（共{len(trades)}笔）")
        tdf = pd.DataFrame(trades)
        tdf["entry_date"] = pd.to_datetime(tdf["entry_date"]).dt.strftime("%Y-%m-%d")
        tdf["exit_date"]  = pd.to_datetime(tdf["exit_date"]).dt.strftime("%Y-%m-%d")
        tdf.columns = ["开仓日期","开仓价","平仓日期","平仓价","收益率(%)","收益额","信号","备注"]

        st.dataframe(
            tdf, use_container_width=True, hide_index=True, height=350,
            column_config={
                "开仓价":    st.column_config.NumberColumn("开仓价",    format="%.2f"),
                "平仓价":    st.column_config.NumberColumn("平仓价",    format="%.2f"),
                "收益率(%)": st.column_config.NumberColumn("收益率(%)", format="%.2f%%"),
                "收益额":    st.column_config.NumberColumn("收益额",    format="%.2f"),
            },
        )

        # 导出
        excel_data = export_excel({
            "回测绩效":   pd.DataFrame([metrics]),
            "交易记录":   tdf,
            "净值曲线":   pd.DataFrame({"净值": equity_curve.values}, index=equity_curve.index),
        })
        st.download_button(
            "导出回测报告(Excel)", excel_data,
            file_name=f"{sym}_backtest_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def _page_backtest_batch(stocks, cache):
    """批量回测：对所有已加载股票跑1日信号回测，汇总统计"""
    from modules.backtest import backtest_next_day_signal

    name_map = load_stock_names()

    col1, col2 = st.columns([2, 1])
    with col1:
        threshold = st.slider("买入阈值", 0.50, 0.80, 0.55, 0.01, key="batch_thresh", format="%.2f")
    with col2:
        st.markdown("")
        run_batch = st.button("开始批量回测", type="primary", key="run_batch_bt", use_container_width=True)

    st.caption("⚠️ 批量回测使用已保存模型的 OOS 测试集（后20%数据），各股票 OOS 期长度不一。")

    if not run_batch:
        st.info("点击「开始批量回测」对所有已加载股票运行信号回测（约2-3分钟）")
        return

    gdata = st.session_state.get("global_data", {})
    rows  = []
    progress = st.progress(0, text="批量回测中...")
    errors   = []

    for i, sym in enumerate(stocks):
        progress.progress((i + 1) / len(stocks), text=f"回测 {name_map.get(sym, sym)} ({i+1}/{len(stocks)})")
        df = cache[sym].get("df", pd.DataFrame())
        if df.empty or len(df) < 100:
            continue
        try:
            macro = _build_macro_data(sym, gdata)
            r = backtest_next_day_signal(sym, df, threshold=threshold, macro_data=macro)
            if not r.get("success"):
                errors.append(f"{sym}: {r.get('message','')}")
                continue
            m = r["metrics"]
            sector = _get_sym_sector(sym)
            rows.append({
                "股票":         name_map.get(sym, sym),
                "代码":         sym,
                "板块":         sector or "—",
                "OOS起始":      r["oos_start"],
                "交易次数":     m["total_trades"],
                "胜率%":        m["win_rate"],
                "策略收益%":    m["total_return"],
                "持有收益%":    r["buy_hold_return"],
                "超额收益%":    round(m["total_return"] - r["buy_hold_return"], 2),
                "平均盈利%":    m["avg_win_pct"],
                "平均亏损%":    m["avg_loss_pct"],
                "最大回撤%":    m["max_drawdown"],
                "夏普比率":     m["sharpe_ratio"],
                "信号触发率%":  m["signal_rate"],
            })
        except Exception as e:
            errors.append(f"{sym}: {e}")

    progress.empty()

    if not rows:
        st.warning("没有可用的回测结果")
        return

    result_df = pd.DataFrame(rows)

    # ── 汇总卡片 ──────────────────────────────────────────────────
    valid   = result_df[result_df["交易次数"] >= 3]
    beat_bh = (valid["超额收益%"] > 0).sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("回测股票数",     len(result_df))
    c2.metric("有效信号（≥3笔）", len(valid))
    c3.metric("跑赢持有",       f"{beat_bh}/{len(valid)} 只",
              delta=f"{beat_bh/len(valid)*100:.0f}%" if len(valid) else None)
    c4.metric("平均胜率",       f"{valid['胜率%'].mean():.1f}%" if len(valid) else "—")
    c5.metric("平均超额收益",   f"{valid['超额收益%'].mean():+.1f}%" if len(valid) else "—")

    st.divider()

    # ── 排序控制 ──────────────────────────────────────────────────
    sort_col = st.selectbox("排序依据", ["超额收益%", "胜率%", "策略收益%", "夏普比率", "交易次数"],
                             key="batch_sort")
    result_df = result_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    watchlist_bt = st.session_state.get("watchlist", set())
    bt_df = result_df.copy()
    bt_df.insert(0, "⭐", bt_df["代码"].isin(watchlist_bt))

    edited_bt = st.data_editor(
        bt_df,
        use_container_width=True,
        hide_index=True,
        height=500,
        column_config={
            "⭐":           st.column_config.CheckboxColumn("⭐", help="加入/移出自选", width="small"),
            "胜率%":        st.column_config.NumberColumn("胜率%",        format="%.1f%%"),
            "策略收益%":    st.column_config.NumberColumn("策略收益%",    format="%.2f%%"),
            "持有收益%":    st.column_config.NumberColumn("持有收益%",    format="%.2f%%"),
            "超额收益%":    st.column_config.NumberColumn("超额收益%",    format="%+.2f%%"),
            "平均盈利%":    st.column_config.NumberColumn("平均盈利%",    format="%.2f%%"),
            "平均亏损%":    st.column_config.NumberColumn("平均亏损%",    format="%.2f%%"),
            "最大回撤%":    st.column_config.NumberColumn("最大回撤%",    format="%.2f%%"),
            "信号触发率%":  st.column_config.NumberColumn("信号触发率%",  format="%.1f%%"),
        },
        disabled=[c for c in bt_df.columns if c != "⭐"],
    )
    bt_page_syms  = set(bt_df["代码"].tolist())
    bt_checked    = set(edited_bt[edited_bt["⭐"]]["代码"].tolist())
    updated_wl_bt = (watchlist_bt - bt_page_syms) | bt_checked
    if updated_wl_bt != watchlist_bt:
        st.session_state["watchlist"] = updated_wl_bt
        save_watchlist(updated_wl_bt)
        st.rerun()

    # ── 板块维度汇总 ──────────────────────────────────────────────
    st.subheader("板块维度汇总")
    sector_df = (
        valid.groupby("板块")
        .agg(
            股票数=("代码", "count"),
            平均胜率=("胜率%", "mean"),
            平均超额收益=("超额收益%", "mean"),
            平均夏普=("夏普比率", "mean"),
        )
        .round(2)
        .sort_values("平均超额收益", ascending=False)
        .reset_index()
    )
    st.dataframe(
        sector_df, use_container_width=True, hide_index=True,
        column_config={
            "平均胜率":     st.column_config.NumberColumn("平均胜率%",   format="%.1f%%"),
            "平均超额收益": st.column_config.NumberColumn("平均超额收益%", format="%+.2f%%"),
        },
    )

    ch1, ch2 = st.columns(2)

    # ── 超额收益分布直方图 ────────────────────────────────────────
    with ch1:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=valid["超额收益%"].values, nbinsx=30,
            marker_color="#33B5E5", opacity=0.75, name="超额收益分布",
        ))
        fig.add_vline(x=0, line_color="#FF4444", line_dash="dash", annotation_text="基准线")
        fig.add_vline(x=valid["超额收益%"].mean(), line_color="#FFBB33",
                      line_dash="dot", annotation_text=f"均值{valid['超额收益%'].mean():+.1f}%")
        fig = _dark_layout(fig, f"超额收益分布（{len(valid)}只有效股票）", height=320)
        st.plotly_chart(fig, use_container_width=True, key="pc_21")

    # ── 板块超额收益柱状图 ────────────────────────────────────────
    with ch2:
        colors = ["#00C851" if v >= 0 else "#FF4444" for v in sector_df["平均超额收益"]]
        fig2 = go.Figure(go.Bar(
            x=sector_df["平均超额收益"],
            y=sector_df["板块"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in sector_df["平均超额收益"]],
            textposition="outside",
        ))
        fig2.add_vline(x=0, line_color="#888", line_dash="dash")
        fig2 = _dark_layout(fig2, "各板块平均超额收益%", height=320)
        fig2.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig2, use_container_width=True, key="pc_22")

    # ── 胜率 vs 超额收益散点图 ────────────────────────────────────
    if len(valid) >= 5:
        fig3 = px.scatter(
            valid, x="胜率%", y="超额收益%",
            color="板块", size="交易次数",
            hover_data=["股票", "代码", "交易次数", "夏普比率"],
            title="胜率 vs 超额收益（气泡大小=交易次数）",
        )
        fig3.add_hline(y=0,  line_color="#FF4444", line_dash="dash")
        fig3.add_vline(x=50, line_color="#888",    line_dash="dash")
        fig3 = _dark_layout(fig3, height=380)
        st.plotly_chart(fig3, use_container_width=True, key="pc_23")

    if errors:
        with st.expander(f"失败 {len(errors)} 只"):
            st.text("\n".join(errors[:20]))

    # 导出
    excel_data = export_excel({"批量回测结果": result_df, "板块汇总": sector_df})
    st.download_button(
        "导出批量回测报告(Excel)", excel_data,
        file_name=f"batch_backtest_{datetime.now().strftime('%Y%m%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


# ══════════════════════════════════════════════════════════════════
# 页面：交易日志
# ══════════════════════════════════════════════════════════════════

def page_trade_log():
    st.markdown("## 交易日志")

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("清空日志", type="secondary"):
            from modules.utils import _write_json, TRADE_LOG_F
            _write_json(TRADE_LOG_F, [])
            st.success("日志已清空")
            st.rerun()

    # ── 手动添加记录 ──────────────────────────────────────────────
    with st.expander("手动添加交易记录"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            m_sym  = st.text_input("股票代码", key="log_sym")
        with c2:
            m_sig  = st.selectbox("操作类型", ["买入","卖出","止损","止盈","观望"], key="log_sig")
        with c3:
            m_price = st.number_input("价格", min_value=0.0, format="%.2f", key="log_price")
        with c4:
            m_note = st.text_input("备注", key="log_note")

        if st.button("添加记录"):
            if m_sym:
                entry = {
                    "symbol":      m_sym.upper(),
                    "signal_text": m_sig,
                    "price":       m_price,
                    "reason":      m_note,
                    "source":      "手动",
                }
                save_trade_log(entry)
                st.success("记录已添加")
                st.rerun()

    # ── 日志展示 ──────────────────────────────────────────────────
    # 优先从数据库读取，降级到 JSON
    db_logs = []
    try:
        db_logs = _db.query_trade_log(limit=500)
    except Exception:
        pass

    if db_logs:
        log_df = pd.DataFrame(db_logs)
    else:
        logs = load_trade_log()
        if not logs:
            st.info("暂无交易日志记录")
            return
        log_df = pd.DataFrame(reversed(logs))

    # 筛选
    filter_sym = st.text_input("按股票代码筛选（留空显示全部）", key="log_filter")
    if filter_sym:
        log_df = log_df[log_df["symbol"].str.contains(filter_sym.upper(), na=False)]

    # 只保留部分列
    show_cols = [c for c in ["timestamp","symbol","name","signal_text","market_type",
                              "price","score","strategy","reason","source"]
                 if c in log_df.columns]
    col_rename = {
        "timestamp": "时间", "symbol": "代码", "name": "名称",
        "signal_text": "操作", "market_type": "行情类型",
        "price": "价格", "score": "评分", "strategy": "策略",
        "reason": "依据", "source": "来源",
    }
    display_df = log_df[show_cols].rename(columns=col_rename)

    st.dataframe(display_df, use_container_width=True, height=450)

    # 导出
    csv_str = export_csv(display_df)
    st.download_button(
        "导出日志(CSV)", csv_str,
        file_name=f"trade_log_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════════════════════════
# 页面：板块热点（简化版，基于yfinance行业ETF）
# ══════════════════════════════════════════════════════════════════

SECTOR_ETFS = {
    "沪深300": "510300.SS",
    "中证500": "510500.SS",
    "科创50":  "588000.SS",
    "创业板":  "159915.SZ",
    "银行ETF": "512800.SS",
    "新能源":  "516160.SS",
    "医疗":    "512170.SS",
    "消费":    "510150.SS",
    "科技":    "515010.SS",
    "军工":    "512660.SS",
}


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_sectors():
    rows = []
    for name, sym in SECTOR_ETFS.items():
        try:
            df = get_stock_data(sym, "日线")
            if not df.empty and len(df) >= 2:
                c1 = float(df["close"].iloc[-1])
                c0 = float(df["close"].iloc[-2])
                chg = (c1 - c0) / c0 * 100
                c5  = float(df["close"].iloc[-6]) if len(df) >= 6 else c1
                chg5 = (c1 - c5) / c5 * 100
                vol = float(df["vol_ratio"].iloc[-1]) if "vol_ratio" in df.columns else 1.0
                rows.append({
                    "板块":      name,
                    "代码":      sym,
                    "最新价":    c1,
                    "日涨跌幅":  chg,
                    "5日涨跌幅": chg5,
                    "量比":      vol,
                })
        except Exception:
            pass
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def page_sector_hotspot():
    st.markdown("## 板块热点")

    with st.spinner("加载板块数据..."):
        df = _fetch_sectors()

    if df.empty:
        st.warning("板块数据加载失败，请稍后重试")
        return

    # ── 涨跌幅榜 ─────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    df_sorted = df.sort_values("日涨跌幅", ascending=False)

    with col1:
        st.subheader("涨幅榜 TOP5")
        top5 = df_sorted.head(5)
        for _, row in top5.iterrows():
            pct = row["日涨跌幅"]
            st.markdown(
                f'<div class="metric-card buy" style="padding:8px 12px;">'
                f'<b>{row["板块"]}</b> '
                f'<span style="color:#00C851;float:right">+{pct:.2f}%</span>'
                f'</div>',
                unsafe_allow_html=True
            )

    with col2:
        st.subheader("跌幅榜 TOP5")
        bot5 = df_sorted.tail(5).iloc[::-1]
        for _, row in bot5.iterrows():
            pct = row["日涨跌幅"]
            st.markdown(
                f'<div class="metric-card sell" style="padding:8px 12px;">'
                f'<b>{row["板块"]}</b> '
                f'<span style="color:#FF4444;float:right">{pct:.2f}%</span>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.divider()

    # ── 板块热力图（柱状） ────────────────────────────────────────
    st.subheader("板块涨跌幅对比")
    fig = go.Figure(go.Bar(
        x=df_sorted["板块"],
        y=df_sorted["日涨跌幅"],
        marker_color=["#FF4B4B" if c >= 0 else "#26A69A" for c in df_sorted["日涨跌幅"]],
        text=[fmt_pct(c) for c in df_sorted["日涨跌幅"]],
        textposition="outside",
    ))
    fig = _dark_layout(fig, "板块日涨跌幅（%）", height=380)
    fig.add_hline(y=0, line_color="#888", line_width=1)
    st.plotly_chart(fig, use_container_width=True, key="pc_24")

    # ── 详细数据表 ────────────────────────────────────────────────
    st.subheader("板块详细数据（点击列头可排序）")
    display_df = df[["板块","代码","最新价","日涨跌幅","5日涨跌幅","量比"]].copy()
    for col in ["最新价","日涨跌幅","5日涨跌幅","量比"]:
        display_df[col] = pd.to_numeric(display_df[col], errors="coerce")
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "最新价":   st.column_config.NumberColumn("最新价",   format="%.3f"),
            "日涨跌幅": st.column_config.NumberColumn("日涨跌幅%", format="%.2f%%"),
            "5日涨跌幅": st.column_config.NumberColumn("5日涨跌幅%", format="%.2f%%"),
            "量比":     st.column_config.NumberColumn("量比",    format="%.2f"),
        },
    )

    # ── 板块交易建议 ──────────────────────────────────────────────
    st.subheader("板块交易建议")
    hot = df_sorted[df_sorted["日涨跌幅"] > 0].head(3)
    weak = df_sorted[df_sorted["日涨跌幅"] < 0].tail(3)

    if not hot.empty:
        hot_names = "、".join(hot["板块"].tolist())
        max_chg   = hot["日涨跌幅"].max()
        if hot["量比"].max() > 1.5:
            st.success(f"强势板块（量价齐升）：{hot_names}，放量上涨，短期动能较强，可关注板块内龙头。")
        else:
            st.info(f"上涨板块：{hot_names}（日涨幅最高{max_chg:.1f}%），量能一般，谨慎追高。")

    if not weak.empty:
        weak_names = "、".join(weak["板块"].tolist())
        st.warning(f"弱势板块：{weak_names}，短期下跌，建议回避或等待企稳后再关注。")


# ══════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════
# 页面：政策分析
# ══════════════════════════════════════════════════════════════════

def page_policy():
    st.markdown("## 🏛️ 国家政策分析")
    st.caption("涵盖全国两会、重大产业政策、货币财政政策、国际形势，识别政策受益/受损股票")

    # ── 分类筛选 ──────────────────────────────────────────────────
    categories = get_policy_categories()
    cat_icons  = [CATEGORY_ICON.get(c, "") + " " + c if c != "全部" else "📋 全部" for c in categories]
    selected_idx = st.selectbox("政策分类", range(len(categories)),
                                 format_func=lambda i: cat_icons[i], key="policy_cat")
    selected_cat = categories[selected_idx]

    policies = get_policies_by_category(selected_cat)

    # ── 汇总卡片 ─────────────────────────────────────────────────
    bull_cnt = sum(1 for p in policies if p["direction"] == "利好")
    bear_cnt = sum(1 for p in policies if p["direction"] == "利空")
    avg_int  = sum(p["intensity"] for p in policies) / len(policies) if policies else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("政策条数",   len(policies))
    c2.metric("利好政策",   f"{bull_cnt} 条", delta="积极")
    c3.metric("利空/风险",  f"{bear_cnt} 条", delta="注意" if bear_cnt > 0 else None,
               delta_color="inverse")
    c4.metric("平均力度",   f"{avg_int:.1f}/5 ★")

    st.divider()

    # ── 政策卡片列表 ──────────────────────────────────────────────
    st.subheader("政策详情")

    for policy in policies:
        direction = policy["direction"]
        d_color   = DIRECTION_COLOR.get(direction, "#aaa")
        cat_icon  = CATEGORY_ICON.get(policy["category"], "")
        stars     = get_intensity_stars(policy["intensity"])

        with st.expander(
            f'{cat_icon} [{direction}] {policy["title"]}  {stars}',
            expanded=(policy["intensity"] >= 4),
        ):
            col_l, col_r = st.columns([2, 1])

            with col_l:
                st.markdown(
                    f'<div style="border-left:4px solid {d_color};padding:8px 14px;'
                    f'background:#1e2130;border-radius:6px;margin-bottom:8px;">'
                    f'<b style="color:{d_color}">{direction}</b> &nbsp;·&nbsp; '
                    f'力度：{stars} &nbsp;·&nbsp; '
                    f'分类：{policy["category"]} &nbsp;·&nbsp; '
                    f'发布：{policy["date"]}'
                    f'</div>',
                    unsafe_allow_html=True
                )
                st.markdown(f"**政策概要：** {policy['summary']}")

                # 受益行业 tags
                sectors = policy.get("sectors", [])
                if sectors:
                    tags = " ".join(
                        f'<span style="background:#2d3147;padding:2px 8px;'
                        f'border-radius:10px;font-size:12px;margin:2px;display:inline-block">'
                        f'{s}</span>' for s in sectors
                    )
                    st.markdown(f"**受益行业：** {tags}", unsafe_allow_html=True)

                if policy.get("risk"):
                    st.markdown(
                        f'<div style="background:#2a1a1a;padding:6px 12px;'
                        f'border-radius:6px;border-left:3px solid #FF4444;font-size:13px;'
                        f'color:#ffaaaa">⚠️ 风险提示：{policy["risk"]}</div>',
                        unsafe_allow_html=True
                    )

            with col_r:
                # 相关股票卡片
                st.markdown("**关联股票**")
                for s in policy.get("stocks", []):
                    sym = s.get("symbol", "")
                    is_hk = ".HK" in sym or sym in ("无A股", "")
                    label_color = d_color
                    warn_icon   = "⚠️ " if "⚠️" in s.get("logic", "") else ""
                    sym_display = f"[HK] {sym}" if is_hk else sym

                    st.markdown(
                        f'<div style="background:#1a1f32;border-radius:6px;'
                        f'padding:6px 10px;margin-bottom:5px;'
                        f'border-left:3px solid {label_color};">'
                        f'<b style="color:#fff">{warn_icon}{s["name"]}</b> '
                        f'<code style="font-size:11px;color:#aaa">{sym_display}</code><br/>'
                        f'<small style="color:#999">{s["logic"].replace("⚠️ ","")}</small>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                # 一键加入监控
                valid_syms = [s["symbol"] for s in policy.get("stocks", [])
                              if s.get("symbol") and ".HK" not in s.get("symbol","")
                              and s.get("symbol") not in ("无A股","")]
                if valid_syms and st.button(
                    f"加入监控池 ({len(valid_syms)}只)",
                    key=f"add_{policy['id']}",
                    use_container_width=True,
                ):
                    merged = list(dict.fromkeys(
                        st.session_state["stocks"] + valid_syms
                    ))
                    st.session_state["stocks"] = merged
                    save_stock_list(merged)
                    _fetch_stock.clear()
                    st.success(f"已添加 {len(valid_syms)} 只，监控池共 {len(merged)} 只")
                    st.rerun()

    st.divider()

    # ── 政策重点研究池（汇总表） ──────────────────────────────────
    st.subheader("政策重点研究股票总表")
    st.caption("从全部政策中提取的受益/风险股票，可一键加入监控")

    all_stocks = get_all_policy_stocks()
    if all_stocks:
        df_stocks = pd.DataFrame(all_stocks)
        df_stocks = df_stocks.rename(columns={
            "name":         "股票名称",
            "symbol":       "代码",
            "direction":    "政策方向",
            "intensity":    "力度",
            "category":     "政策分类",
            "policy_title": "关联政策",
            "logic":        "投资逻辑",
        })
        df_stocks["力度"] = df_stocks["力度"].apply(get_intensity_stars)

        # 按方向分组展示
        for direction, group in df_stocks.groupby("政策方向"):
            color = DIRECTION_COLOR.get(direction, "#aaa")
            st.markdown(
                f'<b style="color:{color};font-size:16px">● {direction}（{len(group)} 只）</b>',
                unsafe_allow_html=True
            )
            st.dataframe(
                group[["股票名称","代码","力度","政策分类","关联政策","投资逻辑"]].reset_index(drop=True),
                use_container_width=True,
                height=min(len(group) * 40 + 50, 320),
            )

        # 导出
        csv_data = export_csv(df_stocks)
        st.download_button(
            "导出政策股票表(CSV)", csv_data,
            file_name=f"policy_stocks_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

    st.divider()

    # ── 个股政策综合评分 ──────────────────────────────────────────
    st.subheader("个股政策影响评估")
    input_sym = st.text_input(
        "输入股票代码（如 600519.SS）查询政策评分",
        placeholder="600519.SS",
        key="policy_stock_query",
    ).strip().upper()

    if input_sym:
        result = score_policy_impact(input_sym)
        net    = result["net_score"]
        color  = "#00C851" if net > 0 else ("#FF4444" if net < 0 else "#FFBB33")

        st.markdown(
            f'<div style="background:#1e2130;border-radius:10px;padding:16px 20px;'
            f'border-left:5px solid {color};">'
            f'<h3 style="color:{color};margin:0">{input_sym} 政策评分：{net:+d} 分</h3>'
            f'<p style="color:#ccc;margin:6px 0 0 0">{result["conclusion"]}</p>'
            f'<small style="color:#888">利好累计 +{result["bull_score"]} | '
            f'利空累计 -{result["bear_score"]}</small>'
            f'</div>',
            unsafe_allow_html=True
        )

        related = result["policies"]
        if related:
            st.markdown("**关联政策详情：**")
            for item in related:
                p    = item["policy"]
                d    = p["direction"]
                dc   = DIRECTION_COLOR.get(d, "#aaa")
                st.markdown(
                    f'<div style="background:#1a1f32;border-radius:6px;padding:8px 12px;'
                    f'margin-bottom:6px;border-left:3px solid {dc}">'
                    f'<b style="color:{dc}">[{d}·{get_intensity_stars(p["intensity"])}]</b> '
                    f'{p["title"]}<br/>'
                    f'<small style="color:#aaa">投资逻辑：{item["stock_logic"]}</small>'
                    f'</div>',
                    unsafe_allow_html=True
                )
        else:
            st.info(f"政策数据库中暂无 {input_sym} 的关联政策记录")

        # 加入重点研究
        if net > 0 and "." in input_sym:
            if st.button(f"将 {input_sym} 加入监控池", key="add_query_stock"):
                merged = list(dict.fromkeys(
                    st.session_state["stocks"] + [input_sym]
                ))
                st.session_state["stocks"] = merged
                save_stock_list(merged)
                _fetch_stock.clear()
                st.success(f"已加入监控池")
                st.rerun()

    st.divider()
    st.info("⚠️ 政策分析基于公开信息整理，不构成投资建议。政策实施效果受执行节奏、市场预期等多重因素影响，请结合技术面综合判断。")


# ══════════════════════════════════════════════════════════════════
# 页面：板块资金流向
# ══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=60)
def _cached_industry_flow(period: str):
    from modules.sector_flow import fetch_industry_fund_flow
    return fetch_industry_fund_flow(period)


@st.cache_data(ttl=60)
def _cached_concept_flow(period: str):
    from modules.sector_flow import fetch_concept_fund_flow
    return fetch_concept_fund_flow(period)


def _flow_bar(net: float, scale: float = 100.0) -> str:
    if net is None:
        return ""
    pct  = min(abs(net) / (scale + 1e-6) * 100, 100)
    color = "#00C851" if net >= 0 else "#FF4444"
    arrow = "▲" if net >= 0 else "▼"
    return (f'<div style="display:flex;align-items:center;gap:6px">'
            f'<div style="background:{color};height:8px;width:{pct:.0f}%;'
            f'border-radius:4px;min-width:4px"></div>'
            f'<span style="color:{color};font-size:12px">{arrow}{abs(net):.1f}亿</span>'
            f'</div>')


def page_sector_flow():
    st.markdown("## 💰 板块资金流向")
    st.caption("东方财富行业/概念实时资金流向 · 龙头股板块聚合统计 · 刷新周期 60 秒")

    col_btn, col_period = st.columns([1, 3])
    with col_btn:
        if st.button("🔄 刷新数据", use_container_width=True):
            _cached_industry_flow.clear()
            _cached_concept_flow.clear()
            st.rerun()
    with col_period:
        period = st.radio("统计周期", ["即时", "3日", "5日", "10日"],
                          horizontal=True, key="flow_period")

    tab_industry, tab_concept, tab_watchlist, tab_treemap = st.tabs([
        "🏭 行业资金流向", "💡 概念资金流向", "🐉 龙头股板块聚合", "🗺️ 热力地图"
    ])

    # ── 行业资金流向 ──────────────────────────────────────────
    with tab_industry:
        with st.spinner("获取行业资金流向…"):
            ind_df = _cached_industry_flow(period)

        if ind_df.empty:
            st.warning("数据暂时无法获取，请稍后重试")
        else:
            # 汇总指标
            total_in  = ind_df["流入亿"].sum()
            total_out = ind_df["流出亿"].sum()
            net_total = ind_df["净流入亿"].sum()
            bull_cnt  = (ind_df["净流入亿"] > 0).sum()
            bear_cnt  = (ind_df["净流入亿"] <= 0).sum()

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("行业总数",  len(ind_df))
            c2.metric("总流入",    f"{total_in:,.0f} 亿")
            c3.metric("总流出",    f"{total_out:,.0f} 亿")
            nc = "#00C851" if net_total >= 0 else "#FF4444"
            c4.metric("全市场净流入", f"{net_total:+,.0f} 亿",
                       delta="资金净流入" if net_total >= 0 else "资金净流出",
                       delta_color="normal" if net_total >= 0 else "inverse")
            c5.metric("净流入行业", f"{bull_cnt} / {len(ind_df)}")

            st.divider()

            col_top, col_bot = st.columns(2)

            with col_top:
                st.markdown("**🔥 资金流入 TOP15**")
                top15 = ind_df.head(15)
                scale = float(top15["净流入亿"].abs().max()) if not top15.empty else 100
                for _, row in top15.iterrows():
                    net = row["净流入亿"]
                    chg = row["涨跌幅%"]
                    cc  = "#00C851" if chg >= 0 else "#FF4444"
                    st.markdown(
                        f'<div style="background:#1a1f32;border-radius:7px;padding:8px 12px;'
                        f'margin-bottom:5px;border-left:3px solid {"#00C851" if net>=0 else "#FF4444"}">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<span style="color:#e0e0e0;font-weight:bold">{row["行业"]}</span>'
                        f'<span style="color:{cc};font-size:12px">{chg:+.2f}%</span></div>'
                        + _flow_bar(net, scale) +
                        f'<div style="font-size:11px;color:#777;margin-top:3px">'
                        f'净流入率 {row["净流入率%"]:.1f}% · {row["公司家数"]}家 · 领涨：{row["领涨股"]} {row["领涨涨跌%"]:+.1f}%</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            with col_bot:
                st.markdown("**❄️ 资金流出 TOP10**")
                bot10 = ind_df.tail(10).iloc[::-1]
                scale2 = float(bot10["净流入亿"].abs().max()) if not bot10.empty else 100
                for _, row in bot10.iterrows():
                    net = row["净流入亿"]
                    chg = row["涨跌幅%"]
                    cc  = "#00C851" if chg >= 0 else "#FF4444"
                    st.markdown(
                        f'<div style="background:#1f1a1a;border-radius:7px;padding:8px 12px;'
                        f'margin-bottom:5px;border-left:3px solid #FF4444">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<span style="color:#e0e0e0;font-weight:bold">{row["行业"]}</span>'
                        f'<span style="color:{cc};font-size:12px">{chg:+.2f}%</span></div>'
                        + _flow_bar(net, scale2) +
                        f'<div style="font-size:11px;color:#777;margin-top:3px">'
                        f'净流入率 {row["净流入率%"]:.1f}% · {row["公司家数"]}家</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            st.divider()
            st.subheader("全行业资金流向明细")

            # 搜索过滤
            kw = st.text_input("搜索行业", placeholder="输入行业名称…", key="ind_flow_kw")
            show_df = ind_df.copy()
            if kw:
                show_df = show_df[show_df["行业"].str.contains(kw, na=False)]

            st.dataframe(
                show_df[["行业","涨跌幅%","净流入亿","净流入率%","流入亿","流出亿","公司家数","领涨股","领涨涨跌%"]],
                use_container_width=True, hide_index=True,
                height=min(len(show_df) * 35 + 60, 500),
                column_config={
                    "涨跌幅%":   st.column_config.NumberColumn("涨跌幅%",   format="%.2f%%"),
                    "净流入亿":  st.column_config.NumberColumn("净流入亿",  format="%.2f"),
                    "净流入率%": st.column_config.NumberColumn("净流入率%", format="%.2f%%"),
                    "流入亿":    st.column_config.NumberColumn("流入亿",    format="%.2f"),
                    "流出亿":    st.column_config.NumberColumn("流出亿",    format="%.2f"),
                    "领涨涨跌%": st.column_config.NumberColumn("领涨涨跌%", format="%.2f%%"),
                },
            )

    # ── 概念资金流向 ──────────────────────────────────────────
    with tab_concept:
        with st.spinner("获取概念资金流向…"):
            con_df = _cached_concept_flow(period)

        if con_df.empty:
            st.warning("概念数据暂时无法获取")
        else:
            c1, c2 = st.columns(2)
            c1.metric("概念总数", len(con_df))
            c2.metric("净流入概念", f"{(con_df['净流入亿']>0).sum()} / {len(con_df)}")

            kw2 = st.text_input("搜索概念", placeholder="如 固态电池、机器人…", key="con_flow_kw")
            show_con = con_df.copy()
            if kw2:
                show_con = show_con[show_con["概念"].str.contains(kw2, na=False)]

            top20 = show_con.head(20)
            if not top20.empty:
                st.markdown("**概念资金净流入 TOP20**")
                fig = px.bar(
                    top20, x="净流入亿", y="概念", orientation="h",
                    color="净流入亿",
                    color_continuous_scale=["#FF4444","#888888","#00C851"],
                    color_continuous_midpoint=0,
                    labels={"净流入亿": "净流入(亿)", "概念": ""},
                    height=500,
                )
                fig.update_layout(
                    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                    font=dict(color="#ccc"),
                    coloraxis_showscale=False,
                    margin=dict(l=0, r=0, t=10, b=0),
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig, use_container_width=True, key="pc_25")

            st.subheader("概念资金流向明细")
            show_con2 = show_con.copy()
            st.dataframe(
                show_con2[["概念","涨跌幅%","净流入亿","流入亿","公司家数","领涨股","领涨涨跌%"]],
                use_container_width=True, hide_index=True,
                height=min(len(show_con2) * 35 + 60, 500),
                column_config={
                    "涨跌幅%":   st.column_config.NumberColumn("涨跌幅%",   format="%.2f%%"),
                    "净流入亿":  st.column_config.NumberColumn("净流入亿",  format="%.2f"),
                    "流入亿":    st.column_config.NumberColumn("流入亿",    format="%.2f"),
                    "领涨涨跌%": st.column_config.NumberColumn("领涨涨跌%", format="%.2f%%"),
                },
            )

    # ── 龙头股板块聚合 ────────────────────────────────────────
    with tab_watchlist:
        st.markdown("### 龙头股板块成交聚合")
        st.caption("基于已加载的 180 只龙头股缓存数据，按 33 个自定义板块汇总成交/信号")

        cache     = st.session_state.get("cache", {})
        name_map  = load_stock_names()
        loaded_cnt = sum(1 for v in cache.values() if not v.get("df", pd.DataFrame()).empty)

        st.info(f"当前已加载 {loaded_cnt}/180 只股票数据（数据越多聚合越准确）")

        try:
            from train_sector_leaders import SECTOR_LEADERS
            from modules.sector_flow import aggregate_watchlist_flow
            agg = aggregate_watchlist_flow(cache, SECTOR_LEADERS, name_map)
        except Exception as e:
            st.error(f"聚合失败: {e}")
            agg = pd.DataFrame()

        if agg.empty or agg["已加载"].sum() == 0:
            st.warning("暂无已加载数据，请先在侧边栏点击「立即刷新」")
        else:
            # 排序选项
            sort_by = st.radio("排序方式", ["净流入估算↓", "平均涨跌%↓", "买入信号↓", "成交额↓"],
                                horizontal=True, key="watchlist_flow_sort")
            sort_map = {
                "净流入估算↓": "净流入估亿",
                "平均涨跌%↓":  "平均涨跌%",
                "买入信号↓":   "买入信号",
                "成交额↓":     "成交额亿",
            }
            sort_key = sort_map.get(sort_by, "净流入估亿")
            agg_sorted = agg.copy()
            agg_sorted[sort_key] = pd.to_numeric(agg_sorted[sort_key], errors="coerce")
            agg_sorted = agg_sorted.sort_values(sort_key, ascending=False, na_position="last")

            # 热板块卡片（净流入正且平均涨跌>0）
            hot = agg_sorted[
                (agg_sorted["净流入估亿"].fillna(0) > 0) &
                (agg_sorted["平均涨跌%"].fillna(0) > 0)
            ].head(6)

            if not hot.empty:
                st.markdown("**🔥 热门板块（资金净流入 & 上涨）**")
                cols = st.columns(min(len(hot), 3))
                for i, (_, row) in enumerate(hot.iterrows()):
                    with cols[i % 3]:
                        chg = row["平均涨跌%"] or 0
                        net = row["净流入估亿"] or 0
                        cc  = "#00C851" if chg >= 0 else "#FF4444"
                        st.markdown(
                            f'<div style="background:#1a2a1a;border-radius:10px;padding:12px;'
                            f'border:1px solid #00C851;text-align:center;">'
                            f'<div style="color:#00C851;font-size:16px;font-weight:bold">{row["板块"]}</div>'
                            f'<div style="color:{cc};font-size:20px;margin:4px 0">{chg:+.2f}%</div>'
                            f'<div style="color:#4CAF50;font-size:13px">净流入 {net:+.1f}亿</div>'
                            f'<div style="color:#888;font-size:11px;margin-top:4px">'
                            f'买信号 {int(row["买入信号"])} · 强度 {row["强度均值"] or "—"} · 领涨 {row["领涨股"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                st.write("")

            # 全板块明细表
            st.subheader("33个板块完整数据")
            display_agg = agg_sorted[
                agg_sorted["已加载"] > 0
            ][["板块","已加载","股票数","平均涨跌%","成交额亿","净流入估亿",
               "买入信号","卖出信号","强度均值","领涨股","领涨幅%"]].copy()

            st.dataframe(
                display_agg,
                use_container_width=True, hide_index=True,
                height=min(len(display_agg) * 38 + 60, 700),
                column_config={
                    "平均涨跌%":  st.column_config.NumberColumn("平均涨跌%",  format="%.2f%%"),
                    "成交额亿":   st.column_config.NumberColumn("成交额亿",   format="%.1f"),
                    "净流入估亿": st.column_config.NumberColumn("净流入估亿", format="%.2f"),
                    "强度均值":   st.column_config.NumberColumn("强度均值",   format="%.1f"),
                    "领涨幅%":    st.column_config.NumberColumn("领涨幅%",    format="%.2f%%"),
                },
            )

    # ── 热力地图 ──────────────────────────────────────────────
    with tab_treemap:
        st.markdown("### 行业资金流向热力地图")

        with st.spinner("生成热力地图…"):
            ind_df2 = _cached_industry_flow(period)

        if not ind_df2.empty:
            # Treemap：面积=成交量(流入+流出)，颜色=净流入
            plot_df = ind_df2.copy()
            plot_df["总成交亿"] = plot_df["流入亿"] + plot_df["流出亿"]
            plot_df["净流入亿_num"] = pd.to_numeric(plot_df["净流入亿"], errors="coerce").fillna(0)

            fig_tree = px.treemap(
                plot_df,
                path=["行业"],
                values="总成交亿",
                color="净流入亿_num",
                color_continuous_scale=["#FF4444", "#333333", "#00C851"],
                color_continuous_midpoint=0,
                custom_data=["涨跌幅%", "净流入亿_num", "公司家数", "领涨股"],
                title=f"行业资金流向热力图（{period}）",
                height=600,
            )
            fig_tree.update_traces(
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "涨跌幅: %{customdata[0]:.2f}%<br>"
                    "净流入: %{customdata[1]:.2f}亿<br>"
                    "公司家数: %{customdata[2]}<br>"
                    "领涨股: %{customdata[3]}<extra></extra>"
                ),
                textfont_size=13,
            )
            fig_tree.update_layout(
                paper_bgcolor="#0e1117",
                font=dict(color="#ccc"),
                margin=dict(l=0, r=0, t=40, b=0),
                coloraxis_colorbar=dict(title="净流入(亿)", tickfont=dict(color="#ccc")),
            )
            st.plotly_chart(fig_tree, use_container_width=True, key="pc_26")

            # 横向柱状图（净流入 Top30）
            st.subheader("行业净流入 Top30 排行")
            top30 = ind_df2.head(30).copy()
            top30["颜色"] = top30["净流入亿"].apply(lambda x: "#00C851" if x >= 0 else "#FF4444")
            fig_bar = go.Figure(go.Bar(
                x=top30["净流入亿"],
                y=top30["行业"],
                orientation="h",
                marker_color=top30["颜色"],
                text=top30["涨跌幅%"].apply(lambda x: f"{x:+.1f}%"),
                textposition="outside",
            ))
            fig_bar.update_layout(
                height=550, paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                font=dict(color="#ccc"),
                xaxis=dict(title="净流入(亿)", gridcolor="#1e2130"),
                yaxis=dict(autorange="reversed"),
                margin=dict(l=0, r=40, t=10, b=0),
            )
            st.plotly_chart(fig_bar, use_container_width=True, key="pc_27")

        else:
            st.warning("热力地图数据加载失败，请稍后重试")


# ══════════════════════════════════════════════════════════════════
# 页面：境外市场（美股 / 港股 / 日经 / 韩股）
# ══════════════════════════════════════════════════════════════════

def page_foreign_market(market: str):
    from config import MARKET_SYMBOLS, MARKET_CURRENCY, MARKET_NAME

    name     = MARKET_NAME.get(market, market.upper())
    currency = MARKET_CURRENCY.get(market, "$")
    syms     = MARKET_SYMBOLS.get(market, [])

    st.markdown(f"## {name} 行情监控")

    # ── 标的选择 ───────────────────────────────────────────────
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        selected = st.multiselect(
            f"选择 {name} 标的（最多8只）",
            options=syms,
            default=syms[:4],
            key=f"foreign_{market}_syms",
        )
    with col2:
        interval_label = st.selectbox("周期", ["日线", "60分钟"],
                                       key=f"foreign_{market}_iv")
    with col3:
        st.markdown("")
        st.markdown("")
        refresh = st.button("刷新数据", key=f"foreign_{market}_refresh",
                            type="primary", use_container_width=True)

    if not selected:
        st.info("请至少选择一只标的")
        return

    # ── 数据加载 ───────────────────────────────────────────────
    @st.cache_data(ttl=300, show_spinner=False)
    def _load(sym, iv):
        df = _fetch_stock(sym, iv)
        if df is not None and not df.empty:
            from modules.indicators import calculate_all_indicators
            df = calculate_all_indicators(df)
        return df

    if refresh:
        _fetch_stock.clear()

    params = st.session_state["params"]

    rows = []
    with st.spinner(f"加载 {name} 数据..."):
        for sym in selected[:8]:
            df = _load(sym, interval_label)
            if df is None or df.empty:
                rows.append({"代码": sym, "价格": None, "涨跌幅%": None,
                             "行情类型": "—", "信号": "—", "评分": None})
                continue
            price  = float(df["close"].iloc[-1])
            chg    = (price / float(df["close"].iloc[-2]) - 1) * 100 if len(df) > 1 else 0
            mtype  = detect_market_type(df, params)
            signal = generate_signal(df, mtype, params)
            score  = calculate_market_score(df,
                         st.session_state.get("global_data", {}), params)
            rows.append({
                "代码":    sym,
                "价格":    round(price, 2),
                "涨跌幅%": round(chg, 2),
                "行情类型": market_type_text(mtype),
                "信号":    signal_text(signal.get("signal", "WATCH")),
                "评分":    score,
            })

    if rows:
        overview_df = pd.DataFrame(rows)
        st.dataframe(
            overview_df,
            use_container_width=True, hide_index=True, height=320,
            column_config={
                "价格":    st.column_config.NumberColumn("价格",    format="%.2f"),
                "涨跌幅%": st.column_config.NumberColumn("涨跌幅%", format="%.2f%%"),
                "评分":    st.column_config.NumberColumn("评分",    format="%.1f"),
            },
        )

    st.divider()

    # ── 个股 K 线详情 ─────────────────────────────────────────
    st.subheader("个股详情")
    detail_sym = st.selectbox("选择标的", selected, key=f"foreign_{market}_detail")
    df = _load(detail_sym, interval_label)

    if df is None or df.empty:
        st.warning(f"{detail_sym} 暂无数据")
        return

    # K 线图
    fig = build_kline_chart(df, detail_sym, detail_sym)
    st.plotly_chart(fig, use_container_width=True, key="pc_28")

    # 策略信号
    mtype  = detect_market_type(df, params)
    signal = generate_signal(df, mtype, params)
    score  = calculate_market_score(df,
                 st.session_state.get("global_data", {}), params)
    stop   = calculate_stop_levels(df, signal, params)
    pos    = get_position_advice(score, signal)

    c1, c2, c3, c4 = st.columns(4)
    sig_val = signal.get("signal", "WATCH")
    c1.markdown(f"""<div class="metric-card {sig_val.lower()}">
        <b>信号</b><br>
        <span style="font-size:1.4em;color:{signal_color(sig_val)}">
        {signal_text(sig_val)}</span></div>""", unsafe_allow_html=True)
    c2.metric("行情评分", f"{score}/10")
    c3.metric("止损价",  fmt_price(stop.get("stop_loss")) if stop else "—")
    c4.metric("止盈价",  fmt_price(stop.get("take_profit")) if stop else "—")

    if signal.get("reason"):
        st.info(f"信号依据：{signal['reason']}")

    # ML 预测
    if st.checkbox("显示 AI 预测", key=f"foreign_{market}_ml"):
        with st.spinner("AI 预测中..."):
            if detail_sym not in st.session_state["ml_models"]:
                st.session_state["ml_models"][detail_sym] = QuantMLModel(detail_sym)
            ml = st.session_state["ml_models"][detail_sym]
            pred = ml.predict(df, st.session_state.get("global_data", {}))
        if pred:
            mc1, mc2 = st.columns(2)
            for col, key, label in [(mc1, "3d", "3日预测"), (mc2, "5d", "5日预测")]:
                p = pred.get(key, {})
                col.markdown(f"**{label}**")
                col.metric("预测方向", p.get("prediction", "—"),
                           delta=p.get("confidence", ""))
                probs = p.get("probabilities", {})
                if probs:
                    col.progress(int(probs.get("上涨", 0)),
                                 text=f"上涨 {probs.get('上涨',0):.1f}%")
                    col.progress(int(probs.get("下跌", 0)),
                                 text=f"下跌 {probs.get('下跌',0):.1f}%")


# ══════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════
# 页面：新闻资讯分析（国内政策 / 国际 / 大宗商品新闻）
# ══════════════════════════════════════════════════════════════════

SENTIMENT_COLOR = {"利好": "#00C851", "偏多": "#4CAF50", "中性": "#888888",
                   "偏空": "#FF9800", "利空": "#FF4444"}
CATEGORY_BADGE  = {"国内政策": "🏛️", "国际动态": "🌐", "大宗商品": "📦",
                   "市场资讯": "📊", "个股": "🔍"}


def _news_card(item: dict):
    sent   = item.get("sentiment", "中性")
    color  = SENTIMENT_COLOR.get(sent, "#888")
    icon   = CATEGORY_BADGE.get(item.get("category",""), "📰")
    link   = item.get("link", "")
    title  = item.get("title","")
    title_html = f'<a href="{link}" target="_blank" style="color:#ddd;text-decoration:none">{title}</a>' if link else title
    pub    = str(item.get("pub_time",""))[:16]
    src    = item.get("source","")
    summary = item.get("summary","")

    st.markdown(
        f'<div style="background:#1a1f32;border-radius:8px;padding:10px 14px;'
        f'margin-bottom:6px;border-left:4px solid {color};">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span style="font-size:14px;color:#e0e0e0">{icon} {title_html}</span>'
        f'<span style="font-size:11px;color:{color};white-space:nowrap;margin-left:10px">'
        f'● {sent}</span></div>'
        f'<div style="font-size:12px;color:#999;margin-top:4px">{pub} &nbsp;|&nbsp; {src}</div>'
        + (f'<div style="font-size:12px;color:#bbb;margin-top:5px;'
           f'border-top:1px solid #2d3147;padding-top:5px">{summary[:200]}</div>'
           if summary and summary != title else "")
        + '</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=300)
def _cached_all_news():
    from modules.news_fetcher import fetch_all_news
    return fetch_all_news(include_rss=False)


@st.cache_data(ttl=120)
def _cached_stock_news(symbol: str):
    from modules.news_fetcher import fetch_stock_news
    return fetch_stock_news(symbol, limit=30)


def page_news():
    st.markdown("## 📰 新闻资讯分析")
    st.caption("聚合东方财富快讯 · 上期所资讯 · 国际新闻 · 情绪实时分析")

    col_btn, col_filter = st.columns([1, 3])
    with col_btn:
        if st.button("🔄 刷新新闻", use_container_width=True):
            _cached_all_news.clear()
            _cached_stock_news.clear()
            st.rerun()

    with st.spinner("正在抓取最新资讯…"):
        df_all = _cached_all_news()

    if df_all.empty:
        st.warning("暂无新闻数据，请稍后重试")
        return

    from modules.news_fetcher import summarize_news
    stats = summarize_news(df_all)

    # ── 统计卡片 ──────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📰 资讯总数", stats.get("total", 0))
    c2.metric("🟢 利好/偏多", stats.get("bull", 0))
    c3.metric("🔴 利空/偏空", stats.get("bear", 0))
    c4.metric("⚪ 中性",      stats.get("neutral", 0))
    bull = stats.get("bull", 0); bear = stats.get("bear", 0)
    total = bull + bear if bull + bear > 0 else 1
    ratio = bull / total * 100
    c5.metric("市场情绪", f"{ratio:.0f}% 偏多" if ratio >= 50 else f"{100-ratio:.0f}% 偏空",
              delta="积极" if ratio >= 50 else "谨慎",
              delta_color="normal" if ratio >= 50 else "inverse")

    st.divider()

    # ── 分类 Tab ──────────────────────────────────────────────
    tab_news, tab_policy, tab_intl, tab_commodity, tab_stock = st.tabs([
        "📋 全部资讯", "🏛️ 国内政策", "🌐 国际动态", "📦 大宗商品", "🔍 个股新闻"
    ])

    def _render_news_list(df: pd.DataFrame, limit: int = 40):
        if df.empty:
            st.info("暂无相关资讯")
            return
        for _, row in df.head(limit).iterrows():
            _news_card(row.to_dict())

    with tab_news:
        col_sent, col_kw = st.columns([2, 3])
        with col_sent:
            sent_filter = st.multiselect(
                "情绪筛选", ["利好","偏多","中性","偏空","利空"],
                default=[], key="news_sent_filter"
            )
        with col_kw:
            kw = st.text_input("关键词搜索", placeholder="输入关键词…", key="news_kw")
        filtered = df_all.copy()
        if sent_filter:
            filtered = filtered[filtered["sentiment"].isin(sent_filter)]
        if kw:
            mask = (filtered["title"].str.contains(kw, na=False) |
                    filtered["summary"].str.contains(kw, na=False))
            filtered = filtered[mask]
        st.caption(f"共 {len(filtered)} 条")
        _render_news_list(filtered, 50)

    with tab_policy:
        df_policy = df_all[df_all["category"] == "国内政策"]
        st.caption(f"共 {len(df_policy)} 条国内政策资讯")
        _render_news_list(df_policy, 40)

    with tab_intl:
        df_intl = df_all[df_all["category"] == "国际动态"]
        st.caption(f"共 {len(df_intl)} 条国际动态")
        _render_news_list(df_intl, 40)

    with tab_commodity:
        df_comm = df_all[df_all["category"] == "大宗商品"]
        st.caption(f"共 {len(df_comm)} 条大宗商品资讯")
        _render_news_list(df_comm, 40)

    with tab_stock:
        sym_input = st.text_input(
            "输入股票代码查询个股新闻",
            placeholder="如 600519.SS  000858.SZ",
            key="stock_news_input",
        ).strip()
        if sym_input:
            with st.spinner(f"加载 {sym_input} 新闻…"):
                stock_news = _cached_stock_news(sym_input)
            if stock_news:
                st.caption(f"{sym_input} 最新 {len(stock_news)} 条新闻")
                for item in stock_news:
                    _news_card(item)
            else:
                st.info("未找到该股票新闻")
        else:
            st.info("请输入股票代码，例如 600519.SS（贵州茅台）")


# ══════════════════════════════════════════════════════════════════
# 页面：期货市场 & 大宗商品分析
# ══════════════════════════════════════════════════════════════════

SECTOR_COLOR = {
    "贵金属": "#FFD700", "有色金属": "#FF9800", "黑色金属": "#78909C",
    "能源化工": "#EF5350", "农产品": "#66BB6A",
}


@st.cache_data(ttl=60)
def _cached_commodity_snapshot():
    from modules.commodities import get_commodity_snapshot
    return get_commodity_snapshot()


@st.cache_data(ttl=300)
def _cached_futures_history(symbol: str):
    from modules.commodities import fetch_futures_history
    return fetch_futures_history(symbol, days=180)


def _chg_badge(pct: float) -> str:
    color = "#00C851" if pct > 0 else ("#FF4444" if pct < 0 else "#888")
    arrow = "▲" if pct > 0 else ("▼" if pct < 0 else "—")
    return f'<span style="color:{color}">{arrow} {pct:+.2f}%</span>'


def page_commodities():
    st.markdown("## 📦 期货市场 & 大宗商品分析")
    st.caption("数据源：国内期货（akshare 实时）+ 国际大宗（yfinance）· 刷新周期 60 秒")

    col_btn, col_r = st.columns([1, 4])
    with col_btn:
        if st.button("🔄 刷新行情", use_container_width=True):
            _cached_commodity_snapshot.clear()
            st.rerun()

    with st.spinner("加载期货行情…"):
        snap = _cached_commodity_snapshot()

    dom  = snap.get("domestic",  pd.DataFrame())
    intl = snap.get("international", pd.DataFrame())
    smry = snap.get("summary", {})

    # ── 顶部统计 ──────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("国内期货品种", smry.get("国内期货总品种", 0))
    c2.metric("上涨品种",   smry.get("上涨品种", 0), delta="↑")
    c3.metric("下跌品种",   smry.get("下跌品种", 0), delta="↓", delta_color="inverse")
    c4.metric("平均涨跌幅",  f"{smry.get('平均涨幅', 0):+.2f}%")

    st.divider()

    tab_dom, tab_intl, tab_detail, tab_impact = st.tabs([
        "🇨🇳 国内期货", "🌐 国际商品", "📈 品种详情", "🔗 A股影响"
    ])

    # ── 国内期货总表 ──────────────────────────────────────────
    with tab_dom:
        if dom.empty:
            st.warning("国内期货数据加载失败，请稍后重试")
        else:
            gainers = snap.get("top_gainers", [])
            losers  = snap.get("top_losers",  [])
            if gainers or losers:
                col_g, col_l = st.columns(2)
                with col_g:
                    st.markdown("**🔥 今日涨幅榜 TOP5**")
                    for r in gainers:
                        st.markdown(
                            f'<div style="background:#1e2a1e;border-radius:6px;padding:6px 12px;'
                            f'margin-bottom:4px;border-left:3px solid #00C851">'
                            f'<b style="color:#e0e0e0">{r["name"]}</b> &nbsp; '
                            f'<b style="color:#fff">{r["price"]}</b> &nbsp; '
                            + _chg_badge(r["change_pct"]) + '</div>',
                            unsafe_allow_html=True
                        )
                with col_l:
                    st.markdown("**❄️ 今日跌幅榜 TOP5**")
                    for r in losers:
                        st.markdown(
                            f'<div style="background:#2a1e1e;border-radius:6px;padding:6px 12px;'
                            f'margin-bottom:4px;border-left:3px solid #FF4444">'
                            f'<b style="color:#e0e0e0">{r["name"]}</b> &nbsp; '
                            f'<b style="color:#fff">{r["price"]}</b> &nbsp; '
                            + _chg_badge(r["change_pct"]) + '</div>',
                            unsafe_allow_html=True
                        )

            st.divider()

            # 按板块分组展示
            from modules.commodities import DOMESTIC_FUTURES
            for sector_name in DOMESTIC_FUTURES.keys():
                sec_df = dom[dom["sector"] == sector_name] if "sector" in dom.columns else pd.DataFrame()
                if sec_df.empty:
                    continue
                color = SECTOR_COLOR.get(sector_name, "#888")
                st.markdown(
                    f'<div style="background:#1a1f32;border-radius:8px;padding:8px 14px;'
                    f'margin-bottom:6px;border-left:4px solid {color};">'
                    f'<b style="color:{color};font-size:15px">{sector_name}</b></div>',
                    unsafe_allow_html=True
                )
                cols = st.columns(min(len(sec_df), 4))
                for idx, (_, row) in enumerate(sec_df.iterrows()):
                    pct = row["change_pct"]
                    pc  = "#00C851" if pct > 0 else ("#FF4444" if pct < 0 else "#888")
                    with cols[idx % 4]:
                        st.markdown(
                            f'<div style="background:#161b2e;border-radius:8px;padding:10px;'
                            f'text-align:center;border:1px solid #2d3147;">'
                            f'<div style="color:#ccc;font-size:13px">{row["name"]}</div>'
                            f'<div style="color:#fff;font-size:18px;font-weight:bold;margin:4px 0">'
                            f'{row["price"]:,.2f}</div>'
                            f'<div style="color:{pc};font-size:14px">'
                            f'{"▲" if pct>0 else "▼" if pct<0 else "—"} {pct:+.2f}%</div>'
                            f'<div style="color:#666;font-size:11px">持仓 {row["position"]:,}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                st.write("")

    # ── 国际商品 ──────────────────────────────────────────────
    with tab_intl:
        if intl.empty:
            st.warning("国际商品数据加载失败")
        else:
            # 能源 | 贵金属 | 农产品 | 金融
            groups = {
                "能源":   ["WTI原油","布伦特原油","天然气"],
                "贵金属": ["黄金","白银"],
                "农产品": ["大豆","玉米","小麦"],
                "金融":   ["美元指数","标普500","VIX恐慌","铜"],
            }
            for grp_name, names in groups.items():
                sub = intl[intl["name"].isin(names)]
                if sub.empty:
                    continue
                st.markdown(f"**{grp_name}**")
                cols = st.columns(len(sub))
                for i, (_, row) in enumerate(sub.iterrows()):
                    pct = row["change_pct"]
                    pc  = "#00C851" if pct > 0 else ("#FF4444" if pct < 0 else "#888")
                    with cols[i]:
                        st.markdown(
                            f'<div style="background:#161b2e;border-radius:8px;padding:10px;'
                            f'text-align:center;border:1px solid #2d3147;">'
                            f'<div style="color:#ccc;font-size:13px">{row["name"]}</div>'
                            f'<div style="color:#fff;font-size:17px;font-weight:bold;margin:3px 0">'
                            f'{row["price"]:,.3f}</div>'
                            f'<div style="color:{pc};font-size:13px">'
                            f'{"▲" if pct>0 else "▼" if pct<0 else "—"} {pct:+.2f}%</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                st.write("")

            # 对比表格
            st.dataframe(
                intl[["name","ticker","price","prev_close","change_pct"]].rename(columns={
                    "name":"品种","ticker":"代码","price":"最新价",
                    "prev_close":"前收","change_pct":"涨跌幅%"
                }),
                use_container_width=True, hide_index=True,
            )

    # ── 品种 K 线详情 ─────────────────────────────────────────
    with tab_detail:
        from modules.commodities import DOMESTIC_FUTURES
        all_symbols = [(name, sym) for items in DOMESTIC_FUTURES.values()
                       for sym, name, *_ in items]
        sym_map = {n: s for n, s in all_symbols}
        sym_names = list(sym_map.keys())

        selected_name = st.selectbox("选择品种", sym_names, key="comm_detail_sym")
        selected_sym  = sym_map.get(selected_name, "RB0")

        with st.spinner(f"加载 {selected_name} 历史 K 线…"):
            hist = _cached_futures_history(selected_sym)

        if hist.empty:
            st.warning("暂无历史数据")
        else:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                row_heights=[0.7, 0.3], vertical_spacing=0.03)
            fig.add_trace(go.Candlestick(
                x=hist["date"], open=hist["open"], high=hist["high"],
                low=hist["low"],  close=hist["close"],
                name=selected_name,
                increasing_line_color="#00C851", decreasing_line_color="#FF4444",
            ), row=1, col=1)
            # MA5 MA20
            for w, c in [(5, "#FFA726"), (20, "#42A5F5")]:
                ma = hist["close"].rolling(w).mean()
                fig.add_trace(go.Scatter(x=hist["date"], y=ma, name=f"MA{w}",
                                         line=dict(color=c, width=1)), row=1, col=1)
            fig.add_trace(go.Bar(x=hist["date"], y=hist.get("volume", pd.Series()),
                                  name="成交量", marker_color="#546E7A"), row=2, col=1)
            fig.update_layout(
                height=520, paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                font=dict(color="#ccc"), xaxis_rangeslider_visible=False,
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=0, r=0, t=10, b=0),
            )
            fig.update_yaxes(gridcolor="#1e2130")
            st.plotly_chart(fig, use_container_width=True, key="pc_29")

            # 统计摘要
            last_close = hist["close"].iloc[-1]
            high_60 = hist["high"].tail(60).max()
            low_60  = hist["low"].tail(60).min()
            chg_20  = (last_close - hist["close"].iloc[-21]) / hist["close"].iloc[-21] * 100 if len(hist) > 21 else 0
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("最新价", f"{last_close:,.2f}")
            cc2.metric("60日最高", f"{high_60:,.2f}")
            cc3.metric("60日最低", f"{low_60:,.2f}")
            cc4.metric("20日涨跌", f"{chg_20:+.1f}%", delta_color="normal" if chg_20 >= 0 else "inverse")

    # ── 大宗商品 → A 股影响分析 ──────────────────────────────
    with tab_impact:
        st.markdown("### 大宗商品涨跌对 A 股板块的传导分析")
        st.caption("根据今日期货涨跌，自动推导对上下游 A 股板块的影响方向")

        if dom.empty:
            st.warning("需要期货数据支撑分析")
        else:
            from modules.commodities import get_commodity_stock_impact
            impacts = get_commodity_stock_impact(dom)

            if not impacts:
                st.info("今日大宗商品涨跌幅较小（<0.3%），对 A 股板块影响中性")
            else:
                bull_impacts = [i for i in impacts if i["direction"] == "利好"]
                bear_impacts = [i for i in impacts if i["direction"] == "利空"]

                col_bull, col_bear = st.columns(2)
                with col_bull:
                    st.markdown("**🟢 利好板块（大宗原料涨价受益）**")
                    for item in bull_impacts:
                        st.markdown(
                            f'<div style="background:#1a2a1a;border-radius:8px;padding:10px 14px;'
                            f'margin-bottom:6px;border-left:4px solid #00C851;">'
                            f'<b style="color:#00C851">● {item["sector"]}</b>'
                            f'<span style="color:#4CAF50;margin-left:10px">{item["avg_change"]:+.1f}%</span><br/>'
                            f'<small style="color:#aaa">{item["reason"]}</small><br/>'
                            f'<small style="color:#666">'
                            + " · ".join(item["commodities"]) + '</small></div>',
                            unsafe_allow_html=True
                        )

                with col_bear:
                    st.markdown("**🔴 承压板块（成本上升或需求下滑）**")
                    for item in bear_impacts:
                        st.markdown(
                            f'<div style="background:#2a1a1a;border-radius:8px;padding:10px 14px;'
                            f'margin-bottom:6px;border-left:4px solid #FF4444;">'
                            f'<b style="color:#FF4444">● {item["sector"]}</b>'
                            f'<span style="color:#FF9800;margin-left:10px">{item["avg_change"]:+.1f}%</span><br/>'
                            f'<small style="color:#aaa">{item["reason"]}</small><br/>'
                            f'<small style="color:#666">'
                            + " · ".join(item["commodities"]) + '</small></div>',
                            unsafe_allow_html=True
                        )

            st.divider()
            st.markdown("### 今日国内期货全品种涨跌一览")
            if not dom.empty:
                show_df = dom[["name","sector","price","change_pct","volume","position"]].rename(columns={
                    "name":"品种","sector":"板块","price":"最新价",
                    "change_pct":"涨跌幅%","volume":"成交量","position":"持仓量"
                })
                st.dataframe(
                    show_df.sort_values("涨跌幅%", ascending=False).reset_index(drop=True),
                    use_container_width=True,
                    hide_index=True,
                )


def page_factor_analysis():
    """
    因子贡献度分析与最优特征选择：
    Tab1 全局特征重要性（跨 190 个已训练模型聚合）
    Tab2 因子类别贡献（技术 vs 宏观各维度）
    Tab3 宏观因子增量价值（纯技术 vs 加入各宏观组合的 CV 精度）
    Tab4 后向剔除最优特征子集
    Tab5 特征相关性 & VIF 多重共线性
    """
    st.markdown("## 🔬 因子贡献度分析与最优化")
    st.caption("基于 Walk-Forward 时序交叉验证 · 跨 190 个已训练模型聚合 · 指导最优特征选择与模型增强")

    cache    = st.session_state.get("cache", {})
    name_map = load_stock_names()

    sub_tabs = st.tabs([
        "📊 全局因子排名",
        "🥧 类别贡献度",
        "🔬 宏观因子价值",
        "✂️ 最优特征子集",
        "🌡️ 相关性分析",
    ])

    # ── Tab1: 全局因子重要性排名 ──────────────────────────────────
    with sub_tabs[0]:
        st.markdown("### 跨所有模型特征重要性聚合")
        st.caption("从 models/ 目录读取所有已训练 LightGBM 模型，提取 feature_importances_ 并取均值/标准差")

        col_h1, col_h2 = st.columns([2, 2])
        with col_h1:
            horizon = st.radio("预测周期", ["3日(lgb3)", "5日(lgb5)"], horizontal=True, key="fa_horizon")
        with col_h2:
            top_n = st.slider("显示 Top N 特征", 10, 55, 30, 5, key="fa_topn")

        horizon_key = "3d" if "3日" in horizon else "5d"

        with st.spinner("正在聚合所有模型的特征重要性..."):
            from modules.factor_analyzer import aggregate_model_importance
            imp_df = aggregate_model_importance(horizon=horizon_key)

        if imp_df.empty:
            st.warning("未找到已训练模型，请先运行批量训练")
        else:
            st.success(f"已聚合 {imp_df['model_count'].max()} 个模型 · {len(imp_df)} 个特征 · 累计重要性 100%")

            show_imp = imp_df.head(top_n)

            # 条形图 + 误差棒
            fig_bar = px.bar(
                show_imp,
                x="imp_pct", y="feature",
                orientation="h",
                color="category",
                error_x="std_imp",
                color_discrete_map={c: v for c, v in
                    __import__("modules.factor_analyzer", fromlist=["CATEGORY_COLORS"])
                    .CATEGORY_COLORS.items()},
                title=f"Top {top_n} 特征重要性（均值 ± 标准差）",
                labels={"imp_pct": "重要性 %", "feature": "特征名", "category": "类别"},
            )
            fig_bar.update_layout(
                height=max(400, top_n * 22),
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0e0"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_bar, use_container_width=True, key="pc_30")

            # 累计重要性曲线
            fig_cum = px.line(
                imp_df.head(top_n), x="rank", y="cum_imp",
                title="累计重要性曲线（越快趋于1说明特征集中）",
                labels={"rank": "特征排名", "cum_imp": "累计重要性"},
                markers=True,
            )
            fig_cum.add_hline(y=0.8, line_dash="dash", line_color="#FFD700",
                              annotation_text="80% 覆盖线", annotation_position="right")
            fig_cum.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e0e0e0"))
            st.plotly_chart(fig_cum, use_container_width=True, key="pc_31")

            # 表格
            with st.expander("完整特征重要性表（可排序）", expanded=False):
                st.dataframe(
                    imp_df[["rank","feature","category","imp_pct","std_imp","model_count"]].rename(columns={
                        "rank":"排名","feature":"特征","category":"类别",
                        "imp_pct":"重要性%","std_imp":"标准差","model_count":"模型数",
                    }),
                    use_container_width=True, hide_index=True,
                )

    # ── Tab2: 因子类别贡献度 ──────────────────────────────────────
    with sub_tabs[1]:
        st.markdown("### 因子类别贡献度（饼图 + 雷达图）")

        with st.spinner("计算类别贡献..."):
            from modules.factor_analyzer import (aggregate_model_importance,
                                                   factor_category_contributions,
                                                   CATEGORY_COLORS)
            imp_df2 = aggregate_model_importance(horizon="3d")
            cat_df = factor_category_contributions(imp_df2)

        if cat_df.empty:
            st.warning("无数据")
        else:
            col_pie, col_radar = st.columns(2)

            with col_pie:
                fig_pie = px.pie(
                    cat_df, values="imp_pct", names="category",
                    title="各类别总贡献占比",
                    color="category",
                    color_discrete_map=CATEGORY_COLORS,
                    hole=0.35,
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                fig_pie.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)",
                                       font=dict(color="#e0e0e0"), showlegend=False)
                st.plotly_chart(fig_pie, use_container_width=True, key="pc_32")

            with col_radar:
                fig_radar = go.Figure(go.Scatterpolar(
                    r=cat_df["imp_pct"].tolist() + [cat_df["imp_pct"].iloc[0]],
                    theta=cat_df["category"].tolist() + [cat_df["category"].iloc[0]],
                    fill="toself",
                    fillcolor="rgba(0,200,132,0.25)",
                    line_color="#00C884",
                    name="重要性%",
                ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, cat_df["imp_pct"].max() * 1.2])),
                    title="因子类别雷达图",
                    height=420,
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e0e0e0"),
                )
                st.plotly_chart(fig_radar, use_container_width=True, key="pc_33")

            # 类别明细表
            st.markdown("#### 类别贡献明细")
            show_cat = cat_df[["category","imp_pct","feat_cnt","top_feat"]].rename(columns={
                "category":"类别","imp_pct":"贡献%","feat_cnt":"特征数","top_feat":"最重要特征"})
            st.dataframe(show_cat, use_container_width=True, hide_index=True)

            # 宏观 vs 技术 对比
            macro_cats  = {"全球市场", "板块资金", "政策因子", "大宗商品"}
            macro_total = cat_df[cat_df["category"].isin(macro_cats)]["imp_pct"].sum()
            tech_total  = cat_df[~cat_df["category"].isin(macro_cats)]["imp_pct"].sum()
            m1, m2, m3 = st.columns(3)
            m1.metric("宏观因子总贡献", f"{macro_total:.1f}%")
            m2.metric("技术指标总贡献", f"{tech_total:.1f}%")
            m3.metric("宏观/技术 比例", f"1 : {tech_total/max(macro_total,0.1):.1f}")

    # ── Tab3: 宏观因子增量价值 ────────────────────────────────────
    with sub_tabs[2]:
        st.markdown("### 宏观因子增量价值（Walk-Forward CV）")
        st.caption("选择一只股票，依次加入各宏观因子组，观察 CV 准确率的增量变化。评估每类宏观因子的实际预测贡献。")

        loaded_syms = [s for s in st.session_state.get("stocks", [])
                       if s in cache and not cache[s].get("df", pd.DataFrame()).empty]
        if not loaded_syms:
            st.warning("请先加载股票数据")
        else:
            sym_sel = st.selectbox("选择分析股票", loaded_syms,
                                    format_func=lambda s: f"{name_map.get(s,s)}  ({s})",
                                    key="fa_macro_sym")
            col_cv1, col_cv2 = st.columns(2)
            with col_cv1:
                cv_splits_m = st.slider("CV 折数", 3, 8, 5, key="fa_cv_macro")
            with col_cv2:
                horizon_m = st.radio("预测周期", ["3日", "5日"], horizontal=True, key="fa_macro_hz")

            if st.button("🔬 评估宏观因子价值", key="run_macro_assess"):
                df_s = cache[sym_sel].get("df", pd.DataFrame())
                gdata = st.session_state.get("global_data", {})
                macro = _build_macro_data(sym_sel, gdata)

                with st.spinner("运行交叉验证（约需 30-60 秒）..."):
                    from modules.factor_analyzer import assess_macro_factor_value
                    result_df = assess_macro_factor_value(
                        df_s, macro_data=macro,
                        horizon_days=3 if "3日" in horizon_m else 5,
                        cv_splits=cv_splits_m,
                    )

                if result_df.empty:
                    st.error("数据不足，无法评估（需要 ≥100 条）")
                else:
                    # 水平条形图：各组合精度
                    fig_macro = px.bar(
                        result_df, x="CV准确率%", y="组合",
                        orientation="h",
                        color="增量贡献%",
                        color_continuous_scale="RdYlGn",
                        color_continuous_midpoint=0,
                        title=f"{name_map.get(sym_sel, sym_sel)} — 各宏观因子组合 CV 精度",
                        text="CV准确率%",
                    )
                    fig_macro.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_macro.update_layout(
                        height=380, yaxis=dict(autorange="reversed"),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e0e0e0"),
                        coloraxis_showscale=False,
                    )
                    st.plotly_chart(fig_macro, use_container_width=True, key="pc_34")

                    # 增量贡献表
                    st.dataframe(
                        result_df[["组合","因子数量","CV准确率%","增量贡献%","说明"]],
                        use_container_width=True, hide_index=True,
                        column_config={
                            "增量贡献%": st.column_config.NumberColumn(
                                "增量贡献%", format="%.2f%%",
                                help="与纯技术基线相比的精度提升"),
                        },
                    )

                    # 关键结论
                    best_row = result_df[result_df["增量贡献%"] == result_df["增量贡献%"].max()].iloc[0]
                    worst_row = result_df[(result_df["增量贡献%"] < 0) &
                                          (result_df["组合"] != "A. 纯技术指标")]
                    st.markdown("#### 结论")
                    st.success(f"**最有价值宏观因子：{best_row['组合']}**  "
                               f"增量贡献 **+{best_row['增量贡献%']:.2f}%** 精度")
                    if not worst_row.empty:
                        for _, r in worst_row.iterrows():
                            st.warning(f"⚠️ {r['组合']} 反而降低精度 {r['增量贡献%']:.2f}%，"
                                       f"可能是噪音因子（当前市场环境下该类数据变化不明显）")

    # ── Tab4: 后向剔除最优特征子集 ────────────────────────────────
    with sub_tabs[3]:
        st.markdown("### 后向剔除法 — 寻找最优特征子集")
        st.caption("从全量特征出发，逐步剔除贡献最小的特征，直到剔除任何特征都会明显降低精度为止")

        loaded_syms = [s for s in st.session_state.get("stocks", [])
                       if s in cache and not cache[s].get("df", pd.DataFrame()).empty]
        if not loaded_syms:
            st.warning("请先加载股票数据")
        else:
            sym_be = st.selectbox("选择分析股票", loaded_syms,
                                   format_func=lambda s: f"{name_map.get(s,s)}  ({s})",
                                   key="fa_be_sym")
            col_be1, col_be2, col_be3 = st.columns(3)
            with col_be1:
                tol = st.slider("容忍精度损失 %", 0.0, 3.0, 0.5, 0.1, key="fa_tol") / 100
            with col_be2:
                cv_be = st.slider("CV 折数", 3, 8, 5, key="fa_cv_be")
            with col_be3:
                hz_be = st.radio("预测周期", ["3日", "5日"], horizontal=True, key="fa_hz_be")

            if st.button("✂️ 开始后向剔除分析", key="run_backward_elim", type="primary"):
                df_be = cache[sym_be].get("df", pd.DataFrame())
                macro_be = _build_macro_data(sym_be, st.session_state.get("global_data", {}))

                with st.spinner("运行后向剔除（需要 1-3 分钟）..."):
                    from modules.factor_analyzer import run_backward_elimination
                    result = run_backward_elimination(
                        df_be, macro_data=macro_be,
                        horizon_days=3 if "3日" in hz_be else 5,
                        cv_splits=cv_be,
                        tolerance=tol,
                    )

                if not result:
                    st.error("数据不足或分析失败")
                else:
                    # 汇总指标
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("原始特征数", result["n_original"])
                    c2.metric("最优特征数", result["n_optimal"],
                              delta=f"-{result['n_original']-result['n_optimal']}")
                    c3.metric("基线 CV 精度", f"{result['baseline_acc']:.1f}%")
                    c4.metric("最优 CV 精度", f"{result['optimal_acc']:.1f}%",
                              delta=f"{result['improvement']:+.1f}%")

                    # 剔除路径折线图
                    path_df = pd.DataFrame(result["elimination_path"])
                    fig_path = px.line(
                        path_df, x="剩余特征数", y="CV准确率%",
                        title="后向剔除路径：特征数 vs CV 精度",
                        markers=True, text="feature",
                    )
                    fig_path.add_hline(
                        y=result["baseline_acc"], line_dash="dash",
                        line_color="#FF4444", annotation_text="基线精度",
                    )
                    fig_path.add_hline(
                        y=result["optimal_acc"], line_dash="dash",
                        line_color="#00C851", annotation_text="最优精度",
                    )
                    fig_path.update_traces(textposition="top center",
                                           textfont_size=9)
                    fig_path.update_layout(
                        height=400, paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e0e0e0"),
                    )
                    st.plotly_chart(fig_path, use_container_width=True, key="pc_35")

                    # 最优特征集 vs 已删除特征集
                    col_keep, col_drop = st.columns(2)
                    with col_keep:
                        st.markdown("#### ✅ 保留特征（最优子集）")
                        imp_map = dict(zip(
                            result["importance_df"]["feature"],
                            result["importance_df"]["imp_pct"]
                        ))
                        keep_df = pd.DataFrame([{
                            "特征": f,
                            "类别": __import__("modules.factor_analyzer",
                                              fromlist=["_feat_to_category"])._feat_to_category(f),
                            "重要性%": round(imp_map.get(f, 0), 3),
                        } for f in result["optimal_features"]]).sort_values("重要性%", ascending=False)
                        st.dataframe(keep_df, use_container_width=True, hide_index=True)

                    with col_drop:
                        st.markdown("#### 🗑️ 已剔除特征（贡献极低）")
                        drop_df = pd.DataFrame([{
                            "特征": f,
                            "类别": __import__("modules.factor_analyzer",
                                              fromlist=["_feat_to_category"])._feat_to_category(f),
                            "重要性%": round(imp_map.get(f, 0), 3),
                        } for f in result["removed_features"]]).sort_values("重要性%", ascending=False)
                        st.dataframe(drop_df, use_container_width=True, hide_index=True)

                    # 保存按钮
                    if st.button("💾 保存最优特征配置（供后续训练使用）", key="save_optimal"):
                        from modules.factor_analyzer import save_optimal_features
                        save_optimal_features(
                            result["optimal_features"],
                            meta={"source_symbol": sym_be,
                                  "baseline_acc": result["baseline_acc"],
                                  "optimal_acc":  result["optimal_acc"],
                                  "tolerance": tol},
                        )
                        st.success(f"已保存 {len(result['optimal_features'])} 个最优特征到 data/optimal_features.json")

                    # 已保存配置提示
                    from modules.factor_analyzer import load_optimal_features
                    saved = load_optimal_features()
                    if saved:
                        st.info(f"当前已保存最优特征：{len(saved)} 个。下次批量训练将自动使用此配置。")

    # ── Tab5: 特征相关性 & VIF ────────────────────────────────────
    with sub_tabs[4]:
        st.markdown("### 特征相关性热力图 & 方差膨胀因子（VIF）")
        st.caption("高相关特征（|r|>0.85）可能互相冗余；高 VIF（>10）说明严重多重共线性")

        loaded_syms = [s for s in st.session_state.get("stocks", [])
                       if s in cache and not cache[s].get("df", pd.DataFrame()).empty]
        if not loaded_syms:
            st.warning("请先加载股票数据")
        else:
            sym_corr = st.selectbox("选择分析股票", loaded_syms,
                                     format_func=lambda s: f"{name_map.get(s,s)}  ({s})",
                                     key="fa_corr_sym")
            corr_cats = st.multiselect(
                "筛选因子类别",
                list(__import__("modules.factor_analyzer",
                                fromlist=["FACTOR_CATEGORIES"]).FACTOR_CATEGORIES.keys()),
                default=["全球市场", "板块资金", "政策因子", "大宗商品",
                         "价格动量", "均线趋势", "RSI"],
                key="fa_corr_cats",
            )

            if st.button("计算相关性矩阵", key="run_corr"):
                df_corr = cache[sym_corr].get("df", pd.DataFrame())
                macro_corr = _build_macro_data(sym_corr, st.session_state.get("global_data", {}))

                with st.spinner("计算中..."):
                    from modules.factor_analyzer import (compute_feature_correlations,
                                                          compute_vif, FACTOR_CATEGORIES)
                    corr_mat = compute_feature_correlations(df_corr, macro_corr)

                if corr_mat.empty:
                    st.error("特征矩阵为空")
                else:
                    # 过滤选择的类别
                    keep_feats = [f for cat in corr_cats
                                    for f in FACTOR_CATEGORIES.get(cat, [])
                                    if f in corr_mat.columns]
                    if not keep_feats:
                        keep_feats = list(corr_mat.columns[:30])
                    sub_corr = corr_mat.loc[keep_feats, keep_feats]

                    fig_heat = px.imshow(
                        sub_corr,
                        color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1,
                        title="特征相关性热力图（仅显示选定类别）",
                        aspect="auto",
                        text_auto=".2f",
                    )
                    fig_heat.update_layout(
                        height=max(450, len(keep_feats) * 28),
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e0e0e0", size=9),
                    )
                    st.plotly_chart(fig_heat, use_container_width=True, key="pc_36")

                    # 高相关对
                    st.markdown("#### 高相关特征对（|r| > 0.80）")
                    high_corr_pairs = []
                    for i in range(len(sub_corr.columns)):
                        for j in range(i + 1, len(sub_corr.columns)):
                            r = sub_corr.iloc[i, j]
                            if abs(r) > 0.80:
                                high_corr_pairs.append({
                                    "特征A": sub_corr.columns[i],
                                    "特征B": sub_corr.columns[j],
                                    "相关系数": round(r, 3),
                                    "说明": "⚠️ 强正相关" if r > 0 else "⚠️ 强负相关",
                                })
                    if high_corr_pairs:
                        hcp_df = pd.DataFrame(high_corr_pairs).sort_values(
                            "相关系数", key=abs, ascending=False)
                        st.dataframe(hcp_df, use_container_width=True, hide_index=True)
                    else:
                        st.success("✅ 未发现强相关（|r|>0.80）特征对，特征间独立性良好")

                    # VIF
                    st.markdown("#### 方差膨胀因子（VIF）")
                    st.caption("VIF < 5: 无共线性 | 5–10: 中度 | >10: 严重（考虑剔除）")
                    with st.spinner("计算 VIF（需要 statsmodels）..."):
                        vif_df = compute_vif(df_corr, macro_corr, max_features=25)

                    if vif_df.empty:
                        st.info("statsmodels 未安装，跳过 VIF。可执行：pip install statsmodels")
                    else:
                        vif_df["诊断"] = vif_df["VIF"].apply(
                            lambda v: "🔴 严重" if v > 10 else ("🟡 中度" if v > 5 else "🟢 正常"))
                        st.dataframe(
                            vif_df[["feature","category","VIF","诊断"]].rename(columns={
                                "feature":"特征","category":"类别"}),
                            use_container_width=True, hide_index=True,
                        )


def page_company_report():
    """公司深度分析报告：财报 + 舆情 + AI 点评"""
    st.markdown("## 🏢 公司深度分析报告")
    st.caption("财报关键指标 · 多年趋势 · 行业对比 · 舆情分析 · AI 综合点评")

    from modules.company_report import (
        fetch_financials, fetch_trend_data, fetch_stock_news,
        aggregate_sentiment, generate_ai_report, fetch_sector_comparison,
    )

    cache    = st.session_state.get("cache", {})
    stocks   = st.session_state.get("stocks", [])
    name_map = load_stock_names()

    # ── 股票选择 ──────────────────────────────────────────────────
    col_sym, col_btn = st.columns([4, 1])
    with col_sym:
        sym = st.selectbox(
            "选择股票", stocks,
            format_func=lambda s: f"{s}  {name_map.get(s, '')}",
            key="report_sym",
        )
    with col_btn:
        st.markdown("")
        gen_btn = st.button("🔍 生成报告", type="primary", key="gen_report_btn", use_container_width=True)

    # API Key 配置（折叠）
    with st.expander("⚙️ AI点评配置（可选）", expanded=False):
        api_key_input = st.text_input(
            "Anthropic API Key（留空则使用规则报告）",
            value=os.environ.get("ANTHROPIC_API_KEY", ""),
            type="password",
            key="report_api_key",
        )
        st.caption("配置后报告将由 Claude 模型生成，未配置时使用规则引擎自动报告。")

    if not gen_btn:
        st.info("选择股票后点击「生成报告」，约需 15-30 秒（首次拉取财报数据）")
        return

    cn_name = name_map.get(sym, sym)
    sector  = _get_sym_sector(sym)
    df_price = cache.get(sym, {}).get("df", pd.DataFrame())

    with st.spinner(f"正在获取 {cn_name} 的财报与新闻数据…"):
        fin_data   = fetch_financials(sym)
        trend_data = fetch_trend_data(sym)
        news_list  = fetch_stock_news(sym, cn_name)
        sentiment  = aggregate_sentiment(news_list)

    metrics = fin_data.get("metrics", {})
    info    = fin_data.get("info", {})

    # 价格摘要
    price_data = {}
    if not df_price.empty:
        price_data["price"]   = round(float(df_price["close"].iloc[-1]), 2)
        price_data["high52w"] = round(float(df_price["high"].rolling(252).max().iloc[-1]), 2)
        price_data["low52w"]  = round(float(df_price["low"].rolling(252).min().iloc[-1]), 2)
    else:
        price_data["price"]   = info.get("currentPrice") or info.get("regularMarketPrice")
        price_data["high52w"] = info.get("fiftyTwoWeekHigh")
        price_data["low52w"]  = info.get("fiftyTwoWeekLow")

    # ── 报告头部 ──────────────────────────────────────────────────
    long_name = info.get("longName") or info.get("shortName") or cn_name
    sector_lbl = info.get("sector") or sector or "—"
    industry   = info.get("industry") or "—"
    website    = info.get("website") or ""
    summary    = info.get("longBusinessSummary") or info.get("description") or ""

    st.markdown(f"### {long_name}")
    st.caption(f"{sym} | {sector_lbl} · {industry}" + (f" | [{website}]({website})" if website else ""))
    if summary:
        with st.expander("公司简介", expanded=False):
            st.write(summary[:1000] + ("…" if len(summary) > 1000 else ""))

    # ── 关键指标卡片 ──────────────────────────────────────────────
    m = metrics
    st.divider()
    st.subheader("📊 关键财务指标")

    def _mc(label, value, fmt="{}", suffix="", help_txt=""):
        if value is None:
            st.metric(label, "N/A", help=help_txt)
        else:
            try:
                st.metric(label, fmt.format(value) + suffix, help=help_txt)
            except Exception:
                st.metric(label, str(value) + suffix, help=help_txt)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1: _mc("市盈率 PE",    m.get("pe_ratio"),    "{:.1f}", "x")
    with c2: _mc("前瞻 PE",      m.get("forward_pe"),  "{:.1f}", "x")
    with c3: _mc("市净率 PB",    m.get("pb_ratio"),    "{:.2f}", "x")
    with c4: _mc("EV/EBITDA",    m.get("ev_ebitda"),   "{:.1f}", "x")
    with c5: _mc("股息率",       m.get("dividend_yield"), "{:.2%}" if m.get("dividend_yield") else "{}", "")
    with c6:
        mc = m.get("market_cap")
        st.metric("市值", f"{mc/1e8:.0f}亿" if mc else "N/A")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1: _mc("ROE",          m.get("roe"),          "{:.1%}")
    with c2: _mc("ROA",          m.get("roa"),          "{:.1%}")
    with c3: _mc("毛利率",       m.get("gross_margin"), "{:.1%}")
    with c4: _mc("净利率",       m.get("net_margin"),   "{:.1%}")
    with c5: _mc("营收增长(YoY)", m.get("revenue_yoy"),  "{:.1f}", "%")
    with c6: _mc("净利增长(YoY)", m.get("netinc_yoy"),   "{:.1f}", "%")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1: _mc("流动比率",     m.get("current_ratio"),  "{:.2f}")
    with c2: _mc("债务/权益",    m.get("debt_to_equity"), "{:.2f}")
    with c3: _mc("资产周转率",   m.get("asset_turnover"), "{:.2f}")
    with c4: _mc("经营CF/营收",  m.get("cash_ratio"),     "{:.1%}")
    with c5: _mc("总资产(亿)",   m.get("total_assets"),   "{:.0f}")
    with c6: _mc("净利润(亿)",   m.get("net_income"),     "{:.1f}")

    # ── 多年趋势图 ────────────────────────────────────────────────
    st.divider()
    st.subheader("📈 财务趋势（近4年）")

    if trend_data:
        ch1, ch2 = st.columns(2)

        with ch1:
            rev  = trend_data.get("revenue", {})
            ninc = trend_data.get("net_income", {})
            if rev.get("dates"):
                fig = go.Figure()
                fig.add_trace(go.Bar(x=rev["dates"],  y=rev["values"],  name="营收(亿)",
                                     marker_color="#33B5E5"))
                fig.add_trace(go.Bar(x=ninc["dates"], y=ninc["values"], name="净利润(亿)",
                                     marker_color="#00C851"))
                fig = _dark_layout(fig, "营收 vs 净利润（亿元）", height=300)
                fig.update_layout(barmode="group")
                st.plotly_chart(fig, use_container_width=True, key="pc_37")
            else:
                st.info("财务趋势数据暂缺")

        with ch2:
            gp  = trend_data.get("gross_profit", {})
            ocf = trend_data.get("oper_cf", {})
            if gp.get("dates") or ocf.get("dates"):
                fig2 = go.Figure()
                if gp.get("dates"):
                    fig2.add_trace(go.Scatter(x=gp["dates"], y=gp["values"], name="毛利润(亿)",
                                              mode="lines+markers", line=dict(color="#FFBB33")))
                if ocf.get("dates"):
                    fig2.add_trace(go.Scatter(x=ocf["dates"], y=ocf["values"], name="经营现金流(亿)",
                                              mode="lines+markers", line=dict(color="#9c27b0")))
                fig2 = _dark_layout(fig2, "毛利润 & 经营现金流（亿元）", height=300)
                st.plotly_chart(fig2, use_container_width=True, key="pc_38")
            else:
                st.info("现金流趋势数据暂缺")
    else:
        st.info("财务趋势数据暂缺（港股/美股结构可能不同）")

    # ── 行业对比 ──────────────────────────────────────────────────
    st.divider()
    st.subheader("🔄 行业对比")
    try:
        from train_sector_leaders import SECTOR_LEADERS
        peer_syms = [s for _, s in SECTOR_LEADERS.get(sector, [])] if sector else []
        if not peer_syms:
            # fallback: 同板块的前几只
            for sec, items in SECTOR_LEADERS.items():
                if any(s == sym for _, s in items):
                    peer_syms = [s for _, s in items]
                    sector = sec
                    break
        if peer_syms:
            with st.spinner("加载同板块对比数据…"):
                comp_df = fetch_sector_comparison(peer_syms[:10], sym)
            if not comp_df.empty:
                # 高亮目标股
                def _highlight_target(row):
                    if row.get("是否目标"):
                        return ["background-color: #1e3a5f"] * len(row)
                    return [""] * len(row)
                show_df = comp_df.drop(columns=["是否目标"])
                st.dataframe(
                    show_df,
                    use_container_width=True, hide_index=True,
                    column_config={
                        "PE":      st.column_config.NumberColumn("PE",    format="%.1f"),
                        "PB":      st.column_config.NumberColumn("PB",    format="%.2f"),
                        "ROE%":    st.column_config.NumberColumn("ROE%",  format="%.1f%%"),
                        "净利率%": st.column_config.NumberColumn("净利率%", format="%.1f%%"),
                        "股息率%": st.column_config.NumberColumn("股息率%", format="%.2f%%"),
                        "市值(亿)": st.column_config.NumberColumn("市值(亿)", format="%.0f"),
                    },
                )
                # 对比雷达图
                num_cols = ["PE", "PB", "ROE%", "净利率%", "股息率%"]
                target_row = comp_df[comp_df["是否目标"]]
                if not target_row.empty and len(comp_df) > 1:
                    avg_row   = comp_df[~comp_df["是否目标"]][num_cols].mean()
                    tgt_vals  = [target_row[c].values[0] or 0 for c in num_cols]
                    avg_vals  = [avg_row[c] or 0 for c in num_cols]
                    radar_fig = go.Figure()
                    radar_fig.add_trace(go.Scatterpolar(
                        r=tgt_vals + [tgt_vals[0]], theta=num_cols + [num_cols[0]],
                        fill="toself", name=cn_name, line_color="#33B5E5"))
                    radar_fig.add_trace(go.Scatterpolar(
                        r=avg_vals + [avg_vals[0]], theta=num_cols + [num_cols[0]],
                        fill="toself", name="板块均值", line_color="#FFBB33", opacity=0.6))
                    radar_fig.update_layout(
                        polar=dict(radialaxis=dict(visible=True)),
                        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                        font=dict(color="#ccc"), height=350,
                        legend=dict(bgcolor="rgba(0,0,0,0)"),
                    )
                    st.plotly_chart(radar_fig, use_container_width=True, key=f"pc_39_{sec}")
        else:
            st.info("未找到同板块股票数据")
    except Exception as e:
        st.info(f"行业对比数据暂缺: {e}")

    # ── 舆情分析 ──────────────────────────────────────────────────
    st.divider()
    st.subheader("📰 舆情分析")

    senti_color = {
        "强势利好": "#00C851", "偏多": "#5CB85C",
        "中性": "#888",
        "偏空": "#FF8800", "强势利空": "#FF4444",
    }
    overall_color = senti_color.get(sentiment["overall"], "#888")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("新闻总数",   sentiment["total"])
    s2.metric("正面新闻",   sentiment["positive"], delta="利多" if sentiment["positive"] > sentiment["negative"] else None)
    s3.metric("负面新闻",   sentiment["negative"], delta="注意" if sentiment["negative"] > 0 else None, delta_color="inverse")
    s4.markdown(f"**整体情绪**")
    s4.markdown(f'<span style="color:{overall_color};font-size:22px;font-weight:700">{sentiment["overall"]}</span>',
                unsafe_allow_html=True)

    # 情绪分布饼图 + 时间轴
    if news_list:
        pie_col, list_col = st.columns([1, 2])
        with pie_col:
            cnt = sentiment["counts"]
            labels = [k for k, v in cnt.items() if v > 0]
            values = [cnt[k] for k in labels]
            colors_pie = {"正面": "#00C851", "偏正": "#5CB85C", "中性": "#888",
                          "偏负": "#FF8800", "负面": "#FF4444"}
            pie_fig = go.Figure(go.Pie(
                labels=labels, values=values,
                marker_colors=[colors_pie.get(l, "#888") for l in labels],
                hole=0.4,
            ))
            pie_fig.update_layout(paper_bgcolor="#0e1117", font=dict(color="#ccc"),
                                  height=250, margin=dict(l=0, r=0, t=20, b=0),
                                  legend=dict(bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(pie_fig, use_container_width=True, key="pc_40")

        with list_col:
            news_df = pd.DataFrame([{
                "时间":   n.get("pub_time", "")[:16],
                "来源":   n.get("source", ""),
                "情绪":   n.get("sentiment", ""),
                "标题":   n.get("title", "")[:60],
            } for n in news_list[:25]])

            def _color_sentiment(val):
                c = {"正面": "color:#00C851", "偏正": "color:#5CB85C",
                     "偏负": "color:#FF8800", "负面": "color:#FF4444"}.get(val, "")
                return c

            st.dataframe(
                news_df, use_container_width=True, hide_index=True,
                height=260,
                column_config={
                    "情绪": st.column_config.TextColumn("情绪", width="small"),
                    "标题": st.column_config.TextColumn("标题", width="large"),
                }
            )

    # 正面 / 负面 新闻高亮
    pos_news = [n for n in news_list if n.get("sentiment") in ("正面", "偏正")]
    neg_news = [n for n in news_list if n.get("sentiment") in ("负面", "偏负")]
    if pos_news or neg_news:
        pc, nc = st.columns(2)
        with pc:
            st.markdown("#### 🟢 正面信号")
            for n in pos_news[:5]:
                link = n.get("link", "")
                title = n.get("title", "")
                if link:
                    st.markdown(f"- [{title[:55]}]({link})  `{n.get('source','')}`")
                else:
                    st.markdown(f"- {title[:55]}  `{n.get('source','')}`")
        with nc:
            st.markdown("#### 🔴 负面信号")
            for n in neg_news[:5]:
                link = n.get("link", "")
                title = n.get("title", "")
                if link:
                    st.markdown(f"- [{title[:55]}]({link})  `{n.get('source','')}`")
                else:
                    st.markdown(f"- {title[:55]}  `{n.get('source','')}`")

    # ── AI 综合点评 ───────────────────────────────────────────────
    st.divider()
    st.subheader("🤖 AI 综合点评")
    api_key = st.session_state.get("report_api_key", "") or os.environ.get("ANTHROPIC_API_KEY", "")

    with st.spinner("AI 正在分析中…"):
        report_text = generate_ai_report(
            symbol=sym,
            cn_name=cn_name,
            metrics=metrics,
            sentiment=sentiment,
            news_list=news_list,
            price_data=price_data,
            sector=sector,
            api_key=api_key,
        )

    st.markdown(report_text)

    # ── 导出 ──────────────────────────────────────────────────────
    st.divider()
    export_text = f"# {cn_name}（{sym}）深度分析报告\n\n{report_text}\n\n---\n*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}*"
    st.download_button(
        "📥 导出报告 (Markdown)",
        export_text.encode("utf-8"),
        file_name=f"report_{sym}_{datetime.now().strftime('%Y%m%d')}.md",
        mime="text/markdown",
    )


def page_opportunity_scanner():
    """
    机会扫描页：综合政策衰减 + 板块资金流向 + 海外市场 + 大宗商品四类宏观因子，
    对全部已加载股票跑 ML 预测并排名，找出当前最佳买入机会。
    """
    st.markdown("## 🎯 智能机会扫描")
    st.caption("综合政策时间衰减 · 板块资金流向 · 海外市场环境 · 期货大宗商品波动 → ML 多因子评分排名")

    cache    = st.session_state.get("cache", {})
    gdata    = st.session_state.get("global_data", {})
    name_map = load_stock_names()

    loaded_syms = [s for s in st.session_state.get("stocks", [])
                   if s in cache and not cache[s].get("df", pd.DataFrame()).empty]

    if not loaded_syms:
        st.warning("暂无已加载数据，请先在侧边栏刷新数据")
        return

    # ── 控制栏 ───────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns([2, 2, 2, 2])
    with col1:
        min_up_prob = st.slider("最低上涨概率(3日)%", 30, 80, 45, 5, key="scan_min_prob")
    with col2:
        min_score = st.slider("最低强度评分", 0, 100, 50, 5, key="scan_min_score")
    with col3:
        signal_filter = st.multiselect("信号过滤",
            ["BUY", "WATCH", "HOLD", "SELL"], default=["BUY", "WATCH"], key="scan_sig_filter")
    with col4:
        sort_by = st.selectbox("排序依据",
            ["综合评分", "上涨概率(3日)", "上涨概率(5日)", "明日涨超2%", "政策因子", "板块流向排名"],
            key="scan_sort")
    min_next_day = st.slider("最低明日涨超2%概率（0=不限）", 0, 80, 0, 5, key="scan_min_next_day")

    run_scan = st.button("🚀 开始扫描", type="primary", key="run_opportunity_scan")
    retrain_all = st.button("🔄 重新训练所有模型（耗时较长）", key="retrain_all_macro")

    # ── 批量重训 ─────────────────────────────────────────────────
    if retrain_all:
        progress = st.progress(0, text="正在预拉取行情数据...")
        intl_df  = _fetch_intl_commodities_cached()
        dom_df   = _fetch_dom_futures_cached()
        flow_df  = _get_sector_flow_df()
        failed   = 0
        for i, sym in enumerate(loaded_syms):
            progress.progress((i + 1) / len(loaded_syms),
                              text=f"训练 {name_map.get(sym, sym)} ({i+1}/{len(loaded_syms)})")
            df = cache[sym].get("df", pd.DataFrame())
            if df.empty or len(df) < 100:
                continue
            try:
                macro = _build_macro_data(sym, gdata, flow_df, intl_df, dom_df)
                model = QuantMLModel(sym)
                r = model.train(df, macro_data=macro)
                if r.get("success"):
                    cache[sym]["ml"] = model.predict(df, macro_data=macro)
                else:
                    failed += 1
            except Exception as _e:
                failed += 1
                logger.warning(f"[{sym}] 重训失败: {_e}")
        progress.empty()
        st.success(f"批量训练完成：成功 {len(loaded_syms)-failed} / 失败 {failed}")
        st.rerun()

    if not run_scan:
        st.info("点击「开始扫描」以使用当前宏观环境预测所有股票机会")
        # 快速预览：展示已有 ml 数据中上涨概率最高的
        preview_rows = []
        for sym in loaded_syms:
            ml = cache[sym].get("ml") or {}
            ml3 = ml.get("3d", {})
            up_p = ml3.get("probabilities", {}).get("上涨", 0)
            if up_p > 0:
                sig = (cache[sym].get("signal") or {}).get("signal", "WATCH")
                preview_rows.append({
                    "股票": f"{name_map.get(sym, sym)}({sym})",
                    "上涨概率(3日)": f"{up_p:.0f}%",
                    "预测方向": ml3.get("prediction", "—"),
                    "可信度": ml3.get("confidence", "—"),
                    "信号": signal_text(sig),
                    "评分": cache[sym].get("score", 0),
                })
        if preview_rows:
            pv_df = pd.DataFrame(preview_rows)
            pv_df["_prob"] = pv_df["上涨概率(3日)"].str.rstrip("%").astype(float)
            pv_df = pv_df.sort_values("_prob", ascending=False).drop(columns=["_prob"])
            st.markdown("#### 现有模型快速预览（点击扫描以获取含宏观因子的最新结果）")
            st.dataframe(pv_df.head(20), use_container_width=True, hide_index=True)
        return

    # ── 正式扫描 ─────────────────────────────────────────────────
    progress = st.progress(0, text="正在加载宏观数据...")
    intl_df  = _fetch_intl_commodities_cached()
    dom_df   = _fetch_dom_futures_cached()
    flow_df  = _get_sector_flow_df()

    rows = []
    for i, sym in enumerate(loaded_syms):
        progress.progress((i + 1) / len(loaded_syms),
                          text=f"扫描 {name_map.get(sym, sym)} ({i+1}/{len(loaded_syms)})")
        data = cache[sym]
        df   = data.get("df", pd.DataFrame())
        sig  = (data.get("signal") or {}).get("signal", "WATCH")
        score = data.get("score", 0)

        if signal_filter and sig not in signal_filter:
            continue
        if score < min_score:
            continue

        try:
            macro = _build_macro_data(sym, gdata, flow_df, intl_df, dom_df)
            model = QuantMLModel(sym)
            ml    = model.predict(df, macro_data=macro)
            # 更新缓存中的 ml（用最新宏观因子）
            data["ml"] = ml
        except Exception as _e:
            logger.debug(f"scan {sym}: {_e}")
            ml = data.get("ml") or {}
            macro = {}

        ml3   = ml.get("3d", {})
        ml5   = ml.get("5d", {})
        up3   = ml3.get("probabilities", {}).get("上涨", 0)
        up5   = ml5.get("probabilities", {}).get("上涨", 0)
        ndp   = ml.get("next_day_up_prob")

        if up3 < min_up_prob:
            continue
        if min_next_day > 0 and (ndp is None or ndp < min_next_day):
            continue

        # 综合评分：ML上涨概率 × 强度评分 × 政策加成 × 板块流向分位
        policy_bonus    = float(macro.get("policy_net",  0.0) or 0.0)
        sector_rank     = float(macro.get("sector_rank_pct", 0.5) or 0.5)
        commodity_boost = float(macro.get("commodity_avg_chg", 0.0) or 0.0)
        composite = (
            up3 * 0.40
            + score * 0.20
            + min(max(policy_bonus * 5, -20), 20) + 20   # 归一到 0-40
            + sector_rank * 15                             # 0-15
            + min(max(commodity_boost * 2, -5), 5) + 5   # 0-10
        )

        sector = _get_sym_sector(sym)
        rows.append({
            "股票":            f"{name_map.get(sym, sym)}",
            "代码":            sym,
            "板块":            sector or "—",
            "信号":            signal_text(sig),
            "强度评分":        score,
            "明日涨超2%%":     round(float(ndp), 1) if ndp is not None else None,
            "上涨概率(3日)%":  round(up3, 1),
            "上涨概率(5日)%":  round(up5, 1),
            "3日预测":         ml3.get("prediction", "—"),
            "5日预测":         ml5.get("prediction", "—"),
            "可信度":          ml3.get("confidence", "—"),
            "政策因子":        round(policy_bonus, 2),
            "板块流向排名":    round(sector_rank, 2),
            "商品波动":        round(commodity_boost, 2),
            "综合评分":        round(composite, 1),
        })

    progress.empty()

    if not rows:
        st.warning("未找到满足条件的机会，请放宽筛选条件")
        return

    result_df = pd.DataFrame(rows)

    # 排序
    sort_col_map = {
        "综合评分":       "综合评分",
        "上涨概率(3日)":  "上涨概率(3日)%",
        "上涨概率(5日)":  "上涨概率(5日)%",
        "明日涨超2%":     "明日涨超2%%",
        "政策因子":       "政策因子",
        "板块流向排名":   "板块流向排名",
    }
    result_df = result_df.sort_values(sort_col_map.get(sort_by, "综合评分"), ascending=False).reset_index(drop=True)

    # ── 汇总统计 ─────────────────────────────────────────────────
    st.success(f"扫描完成：{len(loaded_syms)} 只股票 → **{len(result_df)}** 只满足条件")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("高可信度机会", int((result_df["可信度"] == "高").sum()))
    m2.metric("BUY 信号数",   int((result_df["信号"] == "买入").sum()))
    m3.metric("平均上涨概率", f"{result_df['上涨概率(3日)%'].mean():.1f}%")
    m4.metric("政策利好占比", f"{int((result_df['政策因子'] > 0).mean() * 100)}%")

    # ── 结果表格 ─────────────────────────────────────────────────
    def _color_row(val, col_name):
        if col_name in ("3日预测", "5日预测"):
            if val == "上涨": return "color:#00C851"
            if val == "下跌": return "color:#FF4444"
        if col_name == "信号":
            return f"color:{signal_color(next((k for k,v in {'BUY':'买入','SELL':'卖出','WATCH':'观望','HOLD':'持有'}.items() if v==val), ''))}"
        return ""

    display_cols = ["股票", "代码", "板块", "信号", "强度评分",
                    "明日涨超2%%", "上涨概率(3日)%", "3日预测", "可信度", "上涨概率(5日)%", "5日预测",
                    "政策因子", "板块流向排名", "商品波动", "综合评分"]
    display_cols = [c for c in display_cols if c in result_df.columns]
    scan_df = result_df[display_cols].copy()
    watchlist_sc = st.session_state.get("watchlist", set())
    scan_df.insert(0, "⭐", scan_df["代码"].isin(watchlist_sc))

    edited_sc = st.data_editor(
        scan_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "⭐":             st.column_config.CheckboxColumn("⭐", help="加入/移出自选", width="small"),
            "明日涨超2%%":    st.column_config.NumberColumn("明日涨超2%", format="%.1f%%"),
            "上涨概率(3日)%": st.column_config.NumberColumn("上涨概率(3日)%", format="%.1f%%"),
            "上涨概率(5日)%": st.column_config.NumberColumn("上涨概率(5日)%", format="%.1f%%"),
            "综合评分":       st.column_config.NumberColumn("综合评分",        format="%.1f"),
            "强度评分":       st.column_config.NumberColumn("强度评分",        format="%.1f"),
            "政策因子":       st.column_config.NumberColumn("政策因子",        format="%.2f", help="正=政策利好，负=政策压制，含时间衰减"),
            "板块流向排名":   st.column_config.NumberColumn("板块流向排名",    format="%.2f", help="0=资金流出最多，1=资金流入最多"),
            "商品波动":       st.column_config.NumberColumn("商品波动",        format="%.2f", help="相关大宗商品平均涨跌幅%"),
        },
        disabled=[c for c in scan_df.columns if c != "⭐"],
    )
    scan_page_syms = set(scan_df["代码"].tolist())
    scan_checked   = set(edited_sc[edited_sc["⭐"]]["代码"].tolist())
    updated_wl_sc  = (watchlist_sc - scan_page_syms) | scan_checked
    if updated_wl_sc != watchlist_sc:
        st.session_state["watchlist"] = updated_wl_sc
        save_watchlist(updated_wl_sc)
        st.rerun()

    # ── 因子热力图（Top 20）────────────────────────────────────
    with st.expander("因子分布热力图（Top 20）", expanded=False):
        top20 = result_df.head(20)
        factor_cols = ["强度评分", "上涨概率(3日)%", "政策因子", "板块流向排名", "商品波动"]
        if len(top20) > 0:
            fig = px.imshow(
                top20[factor_cols].T,
                x=top20["股票"].tolist(),
                y=factor_cols,
                color_continuous_scale="RdYlGn",
                title="多因子热力图（绿=正向，红=负向）",
                aspect="auto",
            )
            fig.update_layout(
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0e0"),
            )
            st.plotly_chart(fig, use_container_width=True, key="pc_41")

    # ── 导出 ────────────────────────────────────────────────────
    csv_data = result_df.to_csv(index=False, encoding="utf-8-sig")
    st.download_button("📥 导出结果 CSV", csv_data,
                       file_name=f"opportunity_scan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                       mime="text/csv")


def page_ipo_analysis():
    """新股IPO分析页面"""
    st.subheader("🆕 即将上市新股分析")

    from modules.ipo_analyzer import (
        analyze_all_ipos, SECTOR_REFERENCE_PE,
    )

    # ── 获取外部数据（复用缓存）────────────────────────────────────
    gdata   = _fetch_global()
    flow_df = _get_sector_flow_df()
    intl_df = _fetch_intl_commodities_cached()

    tab1, tab2, tab3 = st.tabs(["📋 即将上市列表", "🔍 新股详情分析", "📊 近期上市表现"])

    # ── Tab1: 即将上市新股列表 ──────────────────────────────────────
    with tab1:
        col1, col2, col3 = st.columns([2, 2, 2])
        with col1:
            days_ahead = st.slider("未来天数范围", 1, 60, 30, key="ipo_days")
        with col2:
            min_score = st.slider("最低评分筛选", 0, 100, 0, key="ipo_min_score")
        with col3:
            refresh_btn = st.button("🔄 刷新数据", key="ipo_refresh")

        cache_key = f"ipo_results_{days_ahead}"
        if refresh_btn or cache_key not in st.session_state:
            with st.spinner("正在分析即将上市新股..."):
                try:
                    df_result = analyze_all_ipos(
                        days_ahead=days_ahead,
                        flow_df=flow_df,
                        intl_df=intl_df,
                        global_data=gdata,
                    )
                    # 展开 scores 嵌套字典为扁平列
                    if not df_result.empty and "scores" in df_result.columns:
                        score_keys = ["板块热度", "政策支持", "市场环境", "估值吸引力", "板块规则奖励"]
                        for sk in score_keys:
                            df_result[sk] = df_result["scores"].apply(
                                lambda s: s.get(sk, {}).get("score", 0) if isinstance(s, dict) else 0
                            )
                            df_result[sk + "_detail"] = df_result["scores"].apply(
                                lambda s: s.get(sk, {}).get("detail", "") if isinstance(s, dict) else ""
                            )
                    st.session_state[cache_key] = df_result
                except Exception as e:
                    st.error(f"获取IPO数据失败: {e}")
                    return

        df_result = st.session_state.get(cache_key)
        if df_result is None or df_result.empty:
            st.info("暂无即将上市新股数据，或数据获取失败。")
            return

        # 筛选
        df_show = df_result[df_result["total_score"] >= min_score].copy() if min_score > 0 else df_result.copy()

        st.caption(f"共找到 {len(df_show)} 只即将上市新股（{days_ahead}天内）")

        # 展示列（英文列名）
        display_cols = [c for c in [
            "code", "name", "board", "industry", "sector",
            "apply_date", "list_date", "issue_price", "issue_pe",
            "total_score", "suggestion",
            "板块热度", "政策支持", "市场环境", "估值吸引力", "板块规则奖励",
        ] if c in df_show.columns]

        st.dataframe(
            df_show[display_cols].reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
            column_config={
                "code":       st.column_config.TextColumn("代码"),
                "name":       st.column_config.TextColumn("名称"),
                "board":      st.column_config.TextColumn("板块"),
                "industry":   st.column_config.TextColumn("行业"),
                "sector":     st.column_config.TextColumn("映射板块"),
                "apply_date": st.column_config.TextColumn("申购日期"),
                "list_date":  st.column_config.TextColumn("上市日期"),
                "issue_price": st.column_config.NumberColumn("发行价", format="%.2f"),
                "issue_pe":   st.column_config.NumberColumn("发行PE", format="%.1f"),
                "total_score": st.column_config.ProgressColumn("综合评分", min_value=0, max_value=115, format="%.1f"),
                "suggestion": st.column_config.TextColumn("建议"),
                "板块热度":   st.column_config.NumberColumn("板块热度(30)", format="%.1f"),
                "政策支持":   st.column_config.NumberColumn("政策支持(25)", format="%.1f"),
                "市场环境":   st.column_config.NumberColumn("市场环境(20)", format="%.1f"),
                "估值吸引力": st.column_config.NumberColumn("估值(25)", format="%.1f"),
                "板块规则奖励": st.column_config.NumberColumn("板块奖励(15)", format="%.1f"),
            },
        )

        # 导出
        export_cols = [c for c in display_cols if c != "scores"]
        csv_data = df_show[export_cols].to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            "📥 导出 CSV",
            csv_data,
            file_name=f"ipo_analysis_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

        # ── 评分分布图 ────────────────────────────────────────
        if len(df_show) >= 3:
            with st.expander("评分分布", expanded=False):
                import plotly.express as px
                fig = px.histogram(
                    df_show, x="total_score", nbins=20,
                    title="新股评分分布",
                    color_discrete_sequence=["#4fc3f7"],
                    labels={"total_score": "综合评分"},
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e0e0e0"),
                    height=280,
                )
                st.plotly_chart(fig, use_container_width=True, key="pc_42")

    # ── Tab2: 新股详情分析 ──────────────────────────────────────────
    with tab2:
        df_all = st.session_state.get(cache_key)
        if df_all is None or df_all.empty:
            st.info("请先在「即将上市列表」标签页加载数据。")
        else:
            options = df_all["name"].tolist() if "name" in df_all.columns else []
            if not options:
                st.info("暂无可分析的新股。")
            else:
                selected = st.selectbox("选择新股查看详情", options, key="ipo_detail_select")
                row = df_all[df_all["name"] == selected].iloc[0]

                total      = float(row.get("total_score", 0))
                suggestion = str(row.get("suggestion", ""))
                row_color  = str(row.get("color", "#aaaaaa"))

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("综合评分", f"{total:.1f} / 115")
                with c2:
                    st.markdown(
                        f"**建议**: <span style='color:{row_color};font-size:1.2em;font-weight:bold'>"
                        f"{suggestion}</span>",
                        unsafe_allow_html=True,
                    )
                with c3:
                    st.metric("发行价", f"¥{row.get('issue_price', '—')}")
                with c4:
                    st.metric("发行PE", f"{row.get('issue_pe', '—')}")

                st.divider()

                # 各维度评分（从已展开的列读取）
                dim_names = ["板块热度", "政策支持", "市场环境", "估值吸引力", "板块规则奖励"]
                dim_maxes = [30, 25, 20, 25, 15]
                dim_vals  = [float(row.get(d, 0)) for d in dim_names]
                dim_norm  = [v / mx * 100 for v, mx in zip(dim_vals, dim_maxes)]

                import plotly.graph_objects as _go
                col_radar, col_bar = st.columns([1, 1])
                with col_radar:
                    fig_radar = _go.Figure(_go.Scatterpolar(
                        r=dim_norm + [dim_norm[0]],
                        theta=dim_names + [dim_names[0]],
                        fill="toself",
                        line_color=row_color,
                        fillcolor="rgba({},{},{},0.2)".format(
                            int(row_color[1:3], 16),
                            int(row_color[3:5], 16),
                            int(row_color[5:7], 16),
                        ) if row_color.startswith("#") and len(row_color) == 7 else row_color,
                    ))
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                        showlegend=False,
                        height=320,
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e0e0e0"),
                        title="各维度得分率（%）",
                    )
                    st.plotly_chart(fig_radar, use_container_width=True, key="pc_43")

                with col_bar:
                    fig_bar = _go.Figure(_go.Bar(
                        x=dim_vals,
                        y=dim_names,
                        orientation="h",
                        marker_color=[row_color] * len(dim_names),
                    ))
                    fig_bar.update_layout(
                        height=320,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e0e0e0"),
                        title="各维度原始得分",
                        xaxis=dict(range=[0, 30]),
                    )
                    st.plotly_chart(fig_bar, use_container_width=True, key="pc_44")

                # 详情文字
                st.subheader("评分详情")
                for d in dim_names:
                    detail = str(row.get(d + "_detail", ""))
                    if detail:
                        with st.expander(d, expanded=True):
                            st.text(detail)

                # 行业参考PE
                sector   = str(row.get("sector", "") or row.get("industry", ""))
                ref_pe   = SECTOR_REFERENCE_PE.get(sector)
                issue_pe = row.get("issue_pe")
                if ref_pe and issue_pe:
                    try:
                        issue_pe_f = float(issue_pe)
                        ratio = issue_pe_f / ref_pe
                        st.info(
                            f"行业参考PE: **{ref_pe}x** | 发行PE: **{issue_pe_f:.1f}x** | "
                            f"溢价率: **{(ratio-1)*100:+.1f}%** "
                            f"{'（偏高）' if ratio > 1.2 else '（合理）' if ratio > 0.8 else '（偏低）'}"
                        )
                    except Exception:
                        pass

    # ── Tab3: 近期上市新股表现 ──────────────────────────────────────
    with tab3:
        st.markdown("#### 近期新股上市表现追踪")

        @st.cache_data(ttl=3600)
        def _fetch_recent_ipos():
            try:
                import akshare as ak
                df = ak.stock_new_ipo_cninfo()
                df.columns = [c.strip() for c in df.columns]
                return df
            except Exception as e:
                return pd.DataFrame()

        recent_df = _fetch_recent_ipos()
        if recent_df.empty:
            st.info("暂无近期新股上市数据。")
        else:
            date_col = None
            for c in recent_df.columns:
                if "上市" in c and "日期" in c:
                    date_col = c
                    break

            if date_col:
                try:
                    recent_df[date_col] = pd.to_datetime(recent_df[date_col], errors="coerce")
                    cutoff = datetime.now() - timedelta(days=90)
                    listed = recent_df[recent_df[date_col] >= cutoff].copy()
                    listed = listed.sort_values(date_col, ascending=False)
                    st.caption(f"最近90天上市新股：{len(listed)} 只")
                    st.dataframe(listed.head(50), use_container_width=True, hide_index=True)
                except Exception:
                    st.dataframe(recent_df.head(50), use_container_width=True, hide_index=True)
            else:
                st.dataframe(recent_df.head(50), use_container_width=True, hide_index=True)

            with st.expander("📝 申购管线（IPO排队）", expanded=False):
                @st.cache_data(ttl=3600)
                def _fetch_ipo_declare():
                    try:
                        import akshare as ak
                        df = ak.stock_ipo_declare_em()
                        return df
                    except Exception as e:
                        return pd.DataFrame()

                declare_df = _fetch_ipo_declare()
                if not declare_df.empty:
                    st.dataframe(declare_df.head(60), use_container_width=True, hide_index=True)
                else:
                    st.info("IPO申报管线数据暂不可用。")


def _render_load_banner():
    """顶部加载进度横幅（非阻塞）。返回 True 表示仍在加载中。"""
    prog = st.session_state.get("_load_progress")
    if not prog:
        return False
    loaded, total = prog
    pct = loaded / max(total, 1)
    col_bar, col_btn = st.columns([6, 1])
    with col_bar:
        st.progress(pct, text=f"⏳ 后台加载中 {loaded}/{total} 只 — 已可浏览现有数据，自选股优先加载")
    with col_btn:
        if st.button("⏸ 暂停", key="_pause_load", help="暂停后台加载"):
            st.session_state.pop("_pending_syms", None)
            st.session_state.pop("_load_progress", None)
            st.rerun()
    return True


def _run_all_arb_scans() -> dict:
    """并发扫描全部6个策略，返回结果字典"""
    import concurrent.futures, traceback
    from modules.arb_strategies.etf_premium    import scan_etf_premium
    from modules.arb_strategies.same_index_etf import scan_same_index_spread
    from modules.arb_strategies.ah_premium     import scan_ah_premium
    from modules.arb_strategies.cb_arbitrage   import scan_cb_arbitrage
    from modules.arb_strategies.sector_hedge   import scan_sector_hedge
    from modules.arb_strategies.repo_mmf       import scan_repo_mmf

    scanners = {
        "etf":    scan_etf_premium,
        "same":   scan_same_index_spread,
        "ah":     scan_ah_premium,
        "cb":     scan_cb_arbitrage,
        "sector": scan_sector_hedge,
        "repo":   scan_repo_mmf,
    }
    results = {}
    errors  = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fn): key for key, fn in scanners.items()}
        try:
            for fut in concurrent.futures.as_completed(futs, timeout=60):
                key = futs[fut]
                try:
                    results[key] = fut.result()
                except Exception as e:
                    results[key] = []
                    errors[key]  = str(e)
        except TimeoutError:
            for fut, key in futs.items():
                if key not in results:
                    results[key] = []
                    errors[key]  = "timeout"
    results["_errors"] = errors
    return results


def _render_execution_guide(results: dict):
    """为每个发现的套利机会生成具体操作步骤"""
    from datetime import datetime as _dt, time as _time

    now   = _dt.now()
    hhmm  = now.time()
    is_morning_open  = _time(9, 25) <= hhmm <= _time(9, 35)
    is_trading       = _time(9, 30) <= hhmm <= _time(15, 0)
    is_tail          = _time(14, 45) <= hhmm <= _time(15, 0)
    is_afternoon     = _time(13, 0)  <= hhmm <= _time(15, 0)

    steps_all = []   # list of (priority, title, steps_md, warning)

    # ── 逆回购 / 货基（时间敏感，排最前）──────────────────────────
    for s in results.get("repo", []):
        if s.urgency not in ("today", "tomorrow"):
            continue
        if s.signal_type == "逆回购":
            steps_all.append((1, f"💰 {s.name}",
                f"""
**执行时间**：{'🔴 今日尾盘（14:50~15:00）' if s.urgency == 'today' else '🟡 明日尾盘'}

**操作步骤**：
1. 打开券商 App → 搜索代码 `204001`（沪市GC001）或 `131810`（深市R-001）
2. 选「买入」，价格输入市价或略低于当前报价
3. 金额 ≥ 10万元（逆回购最低起购额度），数量单位为手（1手=1000元）
4. 14:58 前成交，当晚计息，次日资金到账

**预期收益**：年化 {s.expected_yield:.1f}%，实际计息 {s.actual_days} 天
≈ 10万元到手约 **{10*s.expected_yield/365*s.actual_days:.1f} 元**

**注意**：
- 沪市逆回购需持有沪市股票/ETF作抵押；深市需持深市标的
- 到期自动返还本息，无需操作
""", "节假日前多天计息，紧迫度高" if s.actual_days > 1 else ""))

        elif s.signal_type == "货基套利":
            steps_all.append((1, f"💰 场内货基：{s.name}",
                f"""
**执行时间**：今日尾盘（14:55 前买入）

**操作步骤**：
1. 搜索代码 `511990`（华宝现金添益）或 `511880`（银华日利）
2. 场内「买入」，价格约 ¥1.000，无起购限制
3. 节后首个交易日开盘（9:30~9:35）卖出

**预期收益**：{s.expected_yield:.3f}%（含 {s.actual_days} 天利息）
≈ 1万元到手约 **{10000*s.expected_yield/100:.1f} 元**

**注意**：货基当天买入当天起息，次日起可卖出
""", ""))

    # ── 可转债折价转股（无风险，紧迫）──────────────────────────────
    for s in results.get("cb", []):
        if s.sub_type != "折价转股":
            continue
        steps_all.append((2, f"📄 可转债折价转股：{s.name}",
            f"""
**当前价差**：转债 ¥{s.cb_price} < 转股价值 ¥{s.conv_value:.3f}，折价 {abs(s.premium_pct):.2f}%

**执行步骤**：
1. **买入转债**：搜索 `{s.cb_code}`，按市价或挂单买入（每手 10张 = 面值1000元）
2. **申请转股**：当日收盘后在券商 App → 可转债 → 转股申请，输入转债代码 `{s.cb_code}`
   - 转股价：¥{s.conv_price}，每张转债可换 {100/s.conv_price:.4f} 股正股
3. **次日卖出正股**：T+1 早盘（9:30）挂单卖出到账的 `{s.stock_code}` 股票

**预期净利**：{s.profit_est:.3f}%（扣买卖成本后）
≈ 10万元本金到手约 **{100000*s.profit_est/100:.0f} 元**

**注意**：
- 转股当日不能卖出正股（T日转股，T+1才到账）
- 若正股跌幅 > {abs(s.premium_pct):.2f}%，套利收益被侵蚀
- 操作要快，折价通常当日收敛
""", f"时间敏感！折价 {abs(s.premium_pct):.2f}% 可能盘中消失"))

    # ── 跨境ETF折溢价 ───────────────────────────────────────────────
    for s in results.get("etf", []):
        if s.action not in ("申购套利", "赎回套利"):
            continue
        if s.action == "申购套利":
            steps_all.append((3, f"🌏 跨境ETF申购套利：{s.name}",
                f"""
**当前溢价**：场内 ¥{s.etf_price:.4f} vs 估算净值 ¥{s.est_nav:.4f}，溢价 {s.premium_pct:+.2f}%

**执行步骤**：
1. **T日（今日）**：向基金公司申购 ETF（现金申购，最低一般 1000元/份）
   - 在券商/基金公司App → ETF申购 → 输入 `{s.etf_code}`
2. **T+2日**：申购份额到账后，场内卖出 `{s.etf_code}`，卖价接近申购时的场内价

**预期净利**：{s.profit_est:.2f}%（扣申购+卖出成本）

**注意**：
- T+2 期间场内价可能收敛，建议折溢价 > 1.5% 再操作
- QDII ETF 有每日申购额度限制，额度用完当日无法申购
- 境外市场休市时折溢价可能扩大，但也可能是数据滞后
""", "申购需T+2，存在价格回归风险"))
        else:
            steps_all.append((3, f"🌏 跨境ETF赎回套利：{s.name}",
                f"""
**当前折价**：场内 ¥{s.etf_price:.4f} vs 估算净值 ¥{s.est_nav:.4f}，折价 {s.premium_pct:+.2f}%

**执行步骤**：
1. **T日**：场内买入 `{s.etf_code}`（低于净值）
2. **T日**：申请实物赎回（券商App → ETF赎回 → 选「实物赎回」）
3. **T+2日**：收到成分股，按市价卖出成分股

**预期净利**：{s.profit_est:.2f}%

**注意**：赎回费用较高，折价 > 1% 才值得操作
""", ""))

    # ── 同指数ETF价差 ───────────────────────────────────────────────
    for s in results.get("same", []):
        if s.confidence not in ("high", "medium"):
            continue
        steps_all.append((3, f"📊 同指数ETF价差：{s.index_name}",
            f"""
**偏离**：{s.buy_name} 近{s.lookback_days}日 {s.buy_ret:+.3f}% vs {s.sell_name} {s.sell_ret:+.3f}%，偏离 {s.spread_pct:.3f}%

**执行步骤**：
1. **买入落后方**：搜索 `{s.buy_code}`（{s.buy_name}），当前价 ¥{s.buy_price}，按市价买入
2. **卖出超涨方**：搜索 `{s.sell_code}`（{s.sell_name}），当前价 ¥{s.sell_price}
   - 若已持有：减仓/卖出
   - 若未持有：需融券账户做空（普通账户建议只做买入方）
3. **等待收敛**：通常 3~5 个交易日内两者收益率趋于一致

**预期净利**：{s.profit_est:.3f}%（双边成本后）

**注意**：
- 无融券账户可只操作买入方（落后ETF补涨），放弃卖出方
- 同一指数产品跟踪误差极小，偏离通常 1 周内收敛
""", ""))

    # ── AH比价（中长期，非无风险）──────────────────────────────────
    for s in results.get("ah", []):
        if s.action != "持港清A":
            continue
        steps_all.append((4, f"🇭🇰 AH比价：{s.name}（{s.sector}）",
            f"""
**溢价**：A股 ¥{s.a_price_cny:.2f} vs H股 ¥{s.h_price_cny:.2f}（折CNY），溢价指数 {s.premium_pct:.0f}（A贵{s.premium_pct-100:.1f}%）

**执行思路**（非无风险，方向性配置）：
1. **港股通买入H股**：券商App → 港股通 → 搜索 `{s.h_code}`
   - 港股通每日有额度，正常交易日可用
   - 买入后持有，等待A/H价差收敛
2. **减持对应A股**（可选）：搜索 `{s.a_code}`，逐步减仓
   - 若无A股仓位，跳过此步（做空需融券）

**持仓逻辑**：
- 买港股 = 低价买入同一公司股权
- 减A股 = 卖出高估同一公司股权
- 价差收敛时两腿均获利

**注意**：
- AH价差收敛时间不确定，可能持续数月
- H股流动性低于A股，买卖价差较大
- 港股通T+2结算，A股T+1
- 这是中长期配置策略，非短期套利
""", "注意：AH套利非无风险，需承担一定市场风险"))

    # ── 行业强弱对冲 ────────────────────────────────────────────────
    for s in results.get("sector", []):
        if s.confidence not in ("high", "medium"):
            continue
        if s.ratio_z < 0:  # 多头超弱，买入信号
            steps_all.append((4, f"⚖️ 行业对冲：{s.name}",
                f"""
**信号**：{s.long_name} vs {s.short_name}，比值Z={s.ratio_z:+.2f}（多头超卖）

**执行步骤**：
1. **加强多头仓位**：搜索 `{s.long_code}`（{s.long_name}），当前 ¥{s.long_price}
   - 按组合比例买入，建议占该对冲仓位的 50~60%
2. **持有/少量对冲方**：搜索 `{s.short_code}`（{s.short_name}），当前 ¥{s.short_price}
   - 持有占比 40~50%，起降波动作用

**逻辑**：{s.logic}

**止损参考**：若 Z-score 进一步向 ±3 偏离，考虑逐步平仓

**注意**：双向多头无需融券，适合普通账户
""", ""))

    # ── 无信号 ──────────────────────────────────────────────────────
    if not steps_all:
        st.info("当前无需立即操作的机会，可等待下次扫描")
        return

    # 渲染
    priority_labels = {1: "🔴 今日必做", 2: "🟠 今日操作", 3: "🟡 可选操作", 4: "🔵 中长期配置"}
    current_priority = None
    for priority, title, steps_md, warning in sorted(steps_all, key=lambda x: x[0]):
        if priority != current_priority:
            current_priority = priority
            st.markdown(f"**{priority_labels.get(priority, '')}**")
        with st.expander(title, expanded=(priority <= 2)):
            if warning:
                st.warning(warning)
            st.markdown(steps_md)


def _render_arb_report(results: dict):
    """渲染一键扫描汇总报告"""
    from datetime import datetime as _dt
    errors = results.get("_errors", {})

    # ── 统计总览 ──────────────────────────────────────────────────
    etf_sigs    = results.get("etf",    [])
    same_sigs   = results.get("same",   [])
    ah_sigs     = results.get("ah",     [])
    cb_sigs     = results.get("cb",     [])
    sec_sigs    = results.get("sector", [])
    repo_sigs   = results.get("repo",   [])

    # 筛出高置信度信号
    high_etf    = [s for s in etf_sigs    if s.action in ("申购套利","赎回套利") and s.confidence in ("high","medium")]
    high_same   = [s for s in same_sigs   if s.confidence in ("high","medium")]
    high_ah     = [s for s in ah_sigs     if s.action != "观望"]
    high_cb     = [s for s in cb_sigs     if s.sub_type == "折价转股"]
    med_cb      = [s for s in cb_sigs     if s.sub_type in ("低价双底","下修博弈")]
    high_sec    = [s for s in sec_sigs    if s.confidence in ("high","medium")]
    act_repo    = [s for s in repo_sigs   if s.urgency in ("today","tomorrow")]

    total_actionable = len(high_etf) + len(high_same) + len(high_ah) + len(high_cb) + len(high_sec) + len(act_repo)

    # 顶部 KPI 卡
    st.markdown(f"##### 扫描完成 · {_dt.now().strftime('%Y-%m-%d %H:%M')}　共发现 **{total_actionable}** 个可操作机会")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("🌏 跨境ETF",   f"{len(high_etf)} 个",   delta="有套利" if high_etf   else "无信号", delta_color="normal" if high_etf   else "off")
    c2.metric("📊 同指数ETF", f"{len(high_same)} 个",  delta="有偏离" if high_same  else "无信号", delta_color="normal" if high_same  else "off")
    c3.metric("🇭🇰 AH比价",   f"{len(high_ah)} 个",   delta="有套利" if high_ah    else "无信号", delta_color="normal" if high_ah    else "off")
    c4.metric("📄 可转债",    f"{len(high_cb)+len(med_cb)} 个", delta=f"折价{len(high_cb)}+其他{len(med_cb)}" if cb_sigs else "无信号", delta_color="normal" if high_cb else "off")
    c5.metric("⚖️ 行业对冲",  f"{len(high_sec)} 个",  delta="有信号" if high_sec   else "无信号", delta_color="normal" if high_sec   else "off")
    c6.metric("💰 逆回购",    f"{len(act_repo)} 个",  delta="今日操作" if act_repo  else "常规",   delta_color="normal" if act_repo   else "off")

    st.divider()

    # ── 优先级排序的机会列表 ─────────────────────────────────────
    # 构建统一的机会列表，按梯队排序
    all_opps = []

    # 第一梯队：几乎无风险
    for s in high_cb:
        all_opps.append({"梯队": "🥇 第一梯队", "策略": "可转债折价转股", "标的": s.name,
                          "信号": s.action, "预期收益": f"{s.profit_est:.3f}%", "置信度": "高",
                          "紧迫性": "今日", "_obj": s})
    for s in act_repo:
        all_opps.append({"梯队": "🥇 第一梯队", "策略": "逆回购/货基", "标的": s.name,
                          "信号": s.action[:30], "预期收益": f"{s.expected_yield:.1f}%年化", "置信度": "高",
                          "紧迫性": "今日" if s.urgency == "today" else "明日", "_obj": s})

    # 第二梯队：低风险套利
    for s in high_etf:
        all_opps.append({"梯队": "🥈 第二梯队", "策略": "跨境ETF折溢价", "标的": s.name,
                          "信号": s.action, "预期收益": f"{s.profit_est:.2f}%", "置信度": "中" if s.confidence == "medium" else "高",
                          "紧迫性": "今日", "_obj": s})
    for s in high_same:
        all_opps.append({"梯队": "🥈 第二梯队", "策略": "同指数ETF价差", "标的": s.index_name,
                          "信号": f"买{s.buy_name}卖{s.sell_name}", "预期收益": f"{s.profit_est:.3f}%", "置信度": "中" if s.confidence == "medium" else "高",
                          "紧迫性": "今日", "_obj": s})
    for s in high_ah:
        all_opps.append({"梯队": "🥈 第二梯队", "策略": "AH比价套利", "标的": s.name,
                          "信号": s.action, "预期收益": f"AH溢价{s.premium_pct:.0f}", "置信度": "中" if s.confidence == "medium" else "高",
                          "紧迫性": "中期", "_obj": s})
    for s in high_sec:
        all_opps.append({"梯队": "🥈 第二梯队", "策略": "行业强弱对冲", "标的": s.name,
                          "信号": s.action[:20], "预期收益": f"Z={s.ratio_z:+.2f}", "置信度": "中" if s.confidence == "medium" else "高",
                          "紧迫性": "中期", "_obj": s})

    # 第三梯队：博弈性
    for s in med_cb:
        all_opps.append({"梯队": "🥉 第三梯队", "策略": f"可转债{s.sub_type}", "标的": s.name,
                          "信号": s.action[:20], "预期收益": "—", "置信度": "低",
                          "紧迫性": "中期", "_obj": s})

    if all_opps:
        df_cols = ["梯队", "策略", "标的", "信号", "预期收益", "置信度", "紧迫性"]
        df_opps = pd.DataFrame([{k: v for k, v in o.items() if k != "_obj"} for o in all_opps])

        def _highlight(row):
            color = {"🥇 第一梯队": "#1b5e20", "🥈 第二梯队": "#0d47a1", "🥉 第三梯队": "#4a148c"}.get(row["梯队"], "")
            return [f"background-color: {color}22" for _ in row]

        st.dataframe(
            df_opps.style.apply(_highlight, axis=1),
            hide_index=True,
            use_container_width=True,
            height=min(40 + len(all_opps) * 35, 600),
        )
    else:
        st.info("当前无明显套利信号，市场处于均衡状态")

    # ── 详细说明（可展开） ────────────────────────────────────────
    if high_cb:
        with st.expander(f"🟢 可转债折价转股详情（{len(high_cb)}条）", expanded=True):
            for s in high_cb:
                st.markdown(f"**{s.name}** | 转债{s.cb_price}元 / 转股价值{s.conv_value:.2f}元 | 折价{abs(s.premium_pct):.2f}% | 净利{s.profit_est:.3f}%")
                st.caption(s.reason)

    if act_repo:
        with st.expander(f"🟢 逆回购/货基操作详情（{len(act_repo)}条）", expanded=True):
            for s in act_repo:
                st.markdown(f"**{s.name}** | {s.action} | 年化{s.expected_yield:.1f}% | 计息{s.actual_days}天")
                st.caption(s.reason)

    if high_etf:
        with st.expander(f"🔵 跨境ETF折溢价详情（{len(high_etf)}条）"):
            for s in high_etf:
                st.markdown(f"**{s.name}** | 折溢价{s.premium_pct:+.2f}% | {s.action} | 净利{s.profit_est:.2f}%")
                st.caption(s.reason)

    if high_same:
        with st.expander(f"🔵 同指数ETF价差详情（{len(high_same)}条）"):
            for s in high_same:
                st.markdown(f"**{s.index_name}** | 买{s.buy_name}({s.buy_ret:+.3f}%) 卖{s.sell_name}({s.sell_ret:+.3f}%) | 偏离{s.spread_pct:.3f}% | 净利{s.profit_est:.3f}%")
                st.caption(s.reason)

    if high_ah:
        with st.expander(f"🔵 AH比价套利详情（{len(high_ah)}条）"):
            st.caption("⚠️ 价格来自 yfinance，A股数据可能有延迟；汇率已用USD/CNY交叉汇率校验。请核对后操作。")
            for s in high_ah:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(f"A股 {s.a_code}", f"¥{s.a_price_cny:.3f}")
                c2.metric(f"H股(CNY) {s.h_code}", f"¥{s.h_price_cny:.3f}")
                c3.metric("AH溢价指数", f"{s.premium_pct:.1f}",
                          help="(A价/H价折CNY)×100，100=平价，130=A贵30%")
                c4.metric("操作建议", s.action)
                st.caption(f"💡 {s.reason}")

    if high_sec:
        with st.expander(f"🔵 行业强弱对冲详情（{len(high_sec)}条）"):
            for s in high_sec:
                st.markdown(f"**{s.name}** | Z={s.ratio_z:+.2f} | {s.action}")
                st.caption(s.reason)

    if med_cb:
        with st.expander(f"🟡 可转债低价/下修详情（{len(med_cb)}条）"):
            for s in med_cb:
                st.markdown(f"**[{s.sub_type}] {s.name}** | {s.cb_price}元 | 溢价{s.premium_pct:.1f}%")
                st.caption(s.reason)

    # ── 操作指引 ──────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📝 今日操作指引")
    _render_execution_guide(results)

    # 错误提示
    if errors:
        with st.expander("⚠️ 部分策略获取数据失败"):
            name_map = {"etf": "跨境ETF", "same": "同指数ETF", "ah": "AH比价",
                        "cb": "可转债", "sector": "行业对冲", "repo": "逆回购"}
            for k, e in errors.items():
                st.warning(f"{name_map.get(k, k)}: {e}")


def page_multi_arb():
    """多策略套利机会扫描页面"""
    st.title("⚡ 多策略套利机会")
    st.caption("一站式扫描：跨境ETF折溢价 · 同指数ETF价差 · AH比价 · 可转债套利 · 行业强弱对冲 · 逆回购/货基")

    tab_all, tab_etf, tab_same, tab_ah, tab_cb, tab_sector, tab_repo, tab_auto = st.tabs([
        "📋 一键扫描报告",
        "🌏 跨境ETF折溢价",
        "📊 同指数ETF价差",
        "🇭🇰 AH比价套利",
        "📄 可转债套利",
        "⚖️ 行业强弱对冲",
        "💰 逆回购/货基",
        "🤖 自动执行",
    ])

    # ── 0. 一键扫描报告 ───────────────────────────────────────────
    with tab_all:
        st.markdown("#### 📋 一键扫描全部套利机会")
        st.caption("同时扫描所有6个策略，数据拉取约30~60秒，请耐心等待")
        col_btn, col_hint = st.columns([1, 4])
        with col_btn:
            scan_all = st.button("🚀 开始全量扫描", key="scan_all_btn", type="primary", use_container_width=True)
        with col_hint:
            st.markdown("<br>", unsafe_allow_html=True)
            st.caption("各策略并发拉取，完成后自动生成报告，结果同步至各分策略标签页")

        if scan_all:
            with st.spinner("并发扫描6个策略中，请稍候…"):
                all_results = _run_all_arb_scans()
            st.session_state["_all_arb_results"]  = all_results
            st.session_state["_etf_premium_sigs"] = all_results.get("etf",    [])
            st.session_state["_same_etf_sigs"]    = all_results.get("same",   [])
            st.session_state["_ah_sigs"]           = all_results.get("ah",     [])
            st.session_state["_cb_sigs"]           = all_results.get("cb",     [])
            st.session_state["_sec_sigs"]          = all_results.get("sector", [])
            st.success("扫描完成！")

        if "_all_arb_results" in st.session_state:
            _render_arb_report(st.session_state["_all_arb_results"])
        else:
            st.info("点击「开始全量扫描」生成报告")

    # ── 1. 跨境ETF折溢价 ──────────────────────────────────────────
    with tab_etf:
        st.markdown("#### 🌏 跨境 ETF 折溢价套利")
        st.caption("境外节假日/时差导致场内价格与估算净值偏离，溢价>1.2%申购套利，折价>1.0%赎回套利")
        if st.button("🔍 扫描折溢价", key="scan_etf_btn", type="primary"):
            with st.spinner("拉取境外指数与场内ETF价格…"):
                try:
                    from modules.arb_strategies.etf_premium import scan_etf_premium
                    sigs = scan_etf_premium()
                    st.session_state["_etf_premium_sigs"] = sigs
                except Exception as e:
                    st.error(f"扫描失败: {e}")

        sigs = st.session_state.get("_etf_premium_sigs", [])
        if sigs:
            for s in sigs:
                color   = "#ef5350" if s.action == "申购套利" else ("#26a69a" if s.action == "赎回套利" else "#888")
                action_icon = "🔴" if s.action == "申购套利" else ("🟢" if s.action == "赎回套利" else "⚪")
                with st.expander(
                    f"{action_icon} **{s.name}** | 折溢价 {s.premium_pct:+.2f}% | "
                    f"净利约 {s.profit_est:+.2f}% | {s.action}",
                    expanded=s.action in ("申购套利", "赎回套利"),
                ):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("场内价格", f"¥{s.etf_price:.4f}")
                    c2.metric("估算净值", f"¥{s.est_nav:.4f}")
                    c3.metric("折溢价", f"{s.premium_pct:+.3f}%",
                              delta_color="inverse" if s.premium_pct > 0 else "normal")
                    st.info(s.reason)
        else:
            st.info("点击「扫描折溢价」按钮获取最新数据")

        with st.expander("📖 操作说明"):
            st.markdown("""
**溢价套利（申购）**：场内价 > 净值
1. T日申购一篮子成分股组合（按基金申购规则）
2. T+2日场内卖出 ETF，锁定差价

**折价套利（赎回）**：场内价 < 净值
1. T日场内低价买入 ETF
2. 申请实物赎回换成分股
3. 卖出成分股，净赚折价

**风险**：赎回需 T+2，期间价格有波动风险；小资金可用场内买ETF+等价差收敛替代赎回。
""")

    # ── 2. 同指数ETF价差 ─────────────────────────────────────────
    with tab_same:
        st.markdown("#### 📊 同指数多 ETF 价差套利")
        st.caption("同一指数不同基金公司产品短期不同步，高估卖出+低估买入，几乎无方向性风险")
        if st.button("🔍 扫描价差", key="scan_same_btn", type="primary"):
            with st.spinner("对比各 ETF 实时价格…"):
                try:
                    from modules.arb_strategies.same_index_etf import scan_same_index_spread
                    sigs2 = scan_same_index_spread()
                    st.session_state["_same_etf_sigs"] = sigs2
                except Exception as e:
                    st.error(f"扫描失败: {e}")

        sigs2 = st.session_state.get("_same_etf_sigs", [])
        if sigs2:
            rows = [{"指数": s.index_name,
                     f"买入(落后)": f"{s.buy_name} ¥{s.buy_price}",
                     f"近{s.lookback_days}日收益": f"{s.buy_ret:+.3f}%",
                     f"卖出(超涨)": f"{s.sell_name} ¥{s.sell_price}",
                     f"近{s.lookback_days}日收益 ": f"{s.sell_ret:+.3f}%",
                     "收益偏离%":   f"{s.spread_pct:.4f}%",
                     "净利%":       f"{s.profit_est:.4f}%",
                     "置信度":      s.confidence} for s in sigs2]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            for s in sigs2:
                st.caption(f"💡 {s.reason}")
        else:
            st.info("点击「扫描价差」获取数据")

    # ── 3. AH比价套利 ────────────────────────────────────────────
    with tab_ah:
        st.markdown("#### 🇭🇰 AH 股比价套利")
        st.caption("AH溢价极端偏离时，持港股折价标的+清A股高估，等待价差收敛")

        ah_thr_hi = st.slider("溢价触发阈值（%）", 110, 200, 130, key="ah_thr_hi")
        if st.button("🔍 扫描AH比价", key="scan_ah_btn", type="primary"):
            with st.spinner("获取AH股价格与汇率…"):
                try:
                    from modules.arb_strategies.ah_premium import scan_ah_premium
                    ah_sigs = scan_ah_premium(premium_high=float(ah_thr_hi))
                    st.session_state["_ah_sigs"] = ah_sigs
                except Exception as e:
                    st.error(f"扫描失败: {e}")

        ah_sigs = st.session_state.get("_ah_sigs", [])
        if ah_sigs:
            st.caption("⚠️ 汇率使用 USD/CNY 交叉汇率校验（HKD钉住USD，正常范围0.88~0.96）。价格来自 yfinance，建议核对实际行情后操作。")
            for s in ah_sigs:
                icon = "🔴" if s.action == "持港清A" else "🟢"
                with st.expander(
                    f"{icon} {s.name}（{s.sector}）| AH溢价{s.premium_pct:.0f}（A贵{s.premium_pct-100:.1f}%）| {s.action}",
                    expanded=s.confidence == "high",
                ):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric(f"A股价 ({s.a_code})", f"¥{s.a_price_cny:.3f}")
                    c2.metric(f"H股价(CNY) ({s.h_code})", f"¥{s.h_price_cny:.3f}")
                    c3.metric("AH溢价指数", f"{s.premium_pct:.1f}",
                              help="(A价/H价折CNY)×100，100=平价，130=A贵30%")
                    c4.metric("操作", s.action)
                    st.info(s.reason)
        else:
            st.info("点击「扫描AH比价」获取数据")

    # ── 4. 可转债套利 ────────────────────────────────────────────
    with tab_cb:
        st.markdown("#### 📄 可转债套利")
        st.caption("折价转股（无风险）· 低价双底（防御底仓）· 下修博弈（低赔率高胜率）")
        if st.button("🔍 扫描转债机会", key="scan_cb_btn", type="primary"):
            with st.spinner("获取可转债与正股价格…"):
                try:
                    from modules.arb_strategies.cb_arbitrage import scan_cb_arbitrage
                    cb_sigs = scan_cb_arbitrage()
                    st.session_state["_cb_sigs"] = cb_sigs
                except Exception as e:
                    st.error(f"扫描失败: {e}")

        cb_sigs = st.session_state.get("_cb_sigs", [])
        if cb_sigs:
            type_icon = {"折价转股": "🟢", "低价双底": "🔵", "下修博弈": "🟡"}
            for s in cb_sigs:
                icon = type_icon.get(s.sub_type, "⚪")
                with st.expander(
                    f"{icon} [{s.sub_type}] {s.name} | 转股溢价 {s.premium_pct:+.2f}%"
                    + (f" | 净利 {s.profit_est:.3f}%" if s.sub_type == "折价转股" else ""),
                    expanded=s.sub_type == "折价转股",
                ):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("转债价", f"¥{s.cb_price}")
                    c2.metric("转股价值", f"¥{s.conv_value:.3f}")
                    c3.metric("正股价", f"¥{s.stock_price}")
                    c4.metric("转股溢价率", f"{s.premium_pct:+.2f}%")
                    st.markdown(f"**操作**：{s.action}")
                    st.caption(s.reason)
        else:
            st.info("点击「扫描转债机会」获取数据")

        with st.expander("📖 可转债套利说明"):
            st.markdown("""
| 类型 | 触发条件 | 操作 | 风险 |
|------|---------|------|------|
| **折价转股** | 转债价 < 转股价值 | 买转债→转股→卖正股 | 极低（T+1有微小波动） |
| **低价双底** | 转债价 100~115元 | 底仓持有+ETF对冲 | 低（债性保底） |
| **下修博弈** | 高溢价+低价+回售压力 | 小仓位博弈 | 中（公司可能不下修） |
""")

    # ── 5. 行业强弱对冲 ──────────────────────────────────────────
    with tab_sector:
        st.markdown("#### ⚖️ 行业强弱配对对冲")
        st.caption("双向多头，无需融券。防御仓 + 进攻仓，降低组合波动，不赌大盘方向")

        z_thr = st.slider("Z-score 触发阈值", 1.0, 3.0, 1.5, step=0.1, key="sector_z_thr")
        if st.button("🔍 扫描强弱信号", key="scan_sector_btn", type="primary"):
            with st.spinner("计算行业ETF相对强弱…"):
                try:
                    from modules.arb_strategies.sector_hedge import scan_sector_hedge
                    sec_sigs = scan_sector_hedge(z_threshold=z_thr)
                    st.session_state["_sec_sigs"] = sec_sigs
                except Exception as e:
                    st.error(f"扫描失败: {e}")

        sec_sigs = st.session_state.get("_sec_sigs", [])
        if sec_sigs:
            for s in sec_sigs:
                icon = "🔴" if s.ratio_z < -1.5 else ("🟡" if abs(s.ratio_z) < 2 else "🟢")
                with st.expander(
                    f"{icon} {s.name} | Z={s.ratio_z:+.2f} | {s.action}",
                    expanded=abs(s.ratio_z) > 2,
                ):
                    c1, c2, c3 = st.columns(3)
                    c1.metric(f"多头：{s.long_name}", f"¥{s.long_price}")
                    c2.metric(f"对冲：{s.short_name}", f"¥{s.short_price}")
                    c3.metric("比值Z-score", f"{s.ratio_z:+.2f}")
                    st.info(f"**逻辑**：{s.logic}")
                    st.caption(s.reason)
        else:
            st.info("点击「扫描强弱信号」获取数据")

    # ── 6. 逆回购/货基 ───────────────────────────────────────────
    with tab_repo:
        st.markdown("#### 💰 逆回购 & 场内货基")
        st.caption("月末/季末/节假日前资金紧张期利率飙升，闲置资金躺赚固定收益")

        from modules.arb_strategies.repo_mmf import scan_repo_mmf, _calendar_factor
        from datetime import date as _date

        factor = _calendar_factor(_date.today())
        repo_sigs = scan_repo_mmf()

        # 日历状态展示
        cal_cols = st.columns(4)
        cal_cols[0].metric("距月末", f"{factor['days_to_month_end']}天",
                           delta="⚠️月末区间" if factor["is_month_end_zone"] else "")
        cal_cols[1].metric("季末", "是" if factor["is_quarter_end"] else "否")
        cal_cols[2].metric("年末", "是" if factor["is_year_end"] else "否")
        cal_cols[3].metric("节前计息", f"+{factor['holiday_bonus_days']}天" if factor["holiday_bonus_days"] else "无")

        st.divider()
        urgency_icon = {"today": "🔴", "tomorrow": "🟡", "watch": "⚪"}
        for s in repo_sigs:
            icon = urgency_icon.get(s.urgency, "⚪")
            with st.expander(
                f"{icon} [{s.signal_type}] {s.name} | 预期年化 {s.expected_yield:.1f}% | 计息{s.actual_days}天",
                expanded=s.urgency == "today",
            ):
                c1, c2, c3 = st.columns(3)
                c1.metric("预期年化收益", f"{s.expected_yield:.1f}%")
                c2.metric("持有天数", f"{s.hold_days}天")
                c3.metric("实际计息", f"{s.actual_days}天")
                st.markdown(f"**操作**：{s.action}")
                st.caption(s.reason)

        with st.expander("📖 操作指南"):
            st.markdown("""
**逆回购**（≥10万元起）：
- 沪市：账户有沪市股票/ETF → 买 204001（GC001，1天）
- 深市：账户有深市股票/ETF → 买 131810（R-001，1天）
- 尾盘 14:50~15:00 下单，次交易日到账

**场内货基**（无起购限制）：
- 511990 华宝现金添益（交易便捷，流动性最好）
- 511880 银华日利
- 节假日前买入，节后首日卖出，多天利息一次性到账

**联动技巧**：大额（≥10万）→逆回购；零散资金 → 场内货基
""")

    # ── 8. 自动执行 ───────────────────────────────────────────────
    with tab_auto:
        st.markdown("#### 🤖 套利策略自动执行")
        st.caption("通过 easytrader（同花顺/华泰）或 QMT（迅投）接管下单，crontab 定时触发")

        # 状态卡片
        import os as _os
        cfg_exists    = _os.path.exists("modules/auto_trade/broker_config.json")
        cap_exists    = _os.path.exists("modules/auto_trade/auto_trade_config.json")
        arb_log_path  = "auto_arb.log"
        log_exists    = _os.path.exists(arb_log_path)

        st.markdown("##### 配置状态")
        c1, c2, c3 = st.columns(3)
        c1.metric("broker_config.json", "✅ 已配置" if cfg_exists else "❌ 未配置",
                  delta="券商连接参数" if cfg_exists else "需要创建")
        c2.metric("auto_trade_config.json", "✅ 已配置" if cap_exists else "⚠️ 使用默认",
                  delta="资金配置")
        c3.metric("auto_arb.log", "✅ 有日志" if log_exists else "—",
                  delta="执行记录")

        st.divider()

        # 今日执行记录
        st.markdown("##### 今日执行记录")
        try:
            from modules.auto_trade.risk_guard import get_today_exec_log
            today_log = get_today_exec_log()
            if today_log:
                st.dataframe(pd.DataFrame(today_log)[
                    ["ts", "strategy", "code", "action", "amount_cny", "detail"]
                ].rename(columns={"ts":"时间","strategy":"策略","code":"代码",
                                  "action":"方向","amount_cny":"金额(元)","detail":"备注"}),
                    hide_index=True, use_container_width=True)
            else:
                st.info("今日暂无自动执行记录")
        except Exception as e:
            st.warning(f"读取执行日志失败: {e}")

        st.divider()

        # 手动触发
        st.markdown("##### 手动触发（Dry Run）")
        st.caption("在网页上测试触发，使用 dry_run 模式（不真实下单），验证逻辑是否正确")
        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("💰 测试：逆回购下单", key="test_repo_btn"):
                from modules.auto_trade.broker import DryRunBroker
                from modules.auto_trade.executor import execute_repo
                from modules.arb_strategies.repo_mmf import scan_repo_mmf
                broker = DryRunBroker()
                sigs = [s for s in scan_repo_mmf() if s.signal_type == "逆回购"]
                if sigs:
                    results = execute_repo(broker, sigs[0], amount_cny=100000)
                    for r in results:
                        if r.success:
                            st.success(f"✅ {r.msg}")
                        else:
                            st.error(f"❌ {r.msg}")
                else:
                    st.info("当前无逆回购信号（非月末/季末/节前）")

        with col2:
            if st.button("📊 测试：ETF价差下单", key="test_etf_btn"):
                from modules.auto_trade.broker import DryRunBroker
                from modules.auto_trade.executor import execute_etf_spread
                from modules.arb_strategies.same_index_etf import scan_same_index_spread
                broker = DryRunBroker()
                with st.spinner("扫描ETF价差…"):
                    sigs = [s for s in scan_same_index_spread() if s.confidence == "high"]
                if sigs:
                    results = execute_etf_spread(broker, sigs[0], amount_cny=20000)
                    for r in results:
                        st.success(f"✅ {r.msg}") if r.success else st.error(f"❌ {r.msg}")
                else:
                    st.info("当前无高置信度ETF价差信号")

        with col3:
            if st.button("🌏 测试：ETF溢价提醒", key="test_etf_prem_btn"):
                from modules.auto_trade.executor import execute_etf_premium_alert
                from modules.arb_strategies.etf_premium import scan_etf_premium
                with st.spinner("扫描跨境ETF…"):
                    sigs = [s for s in scan_etf_premium()
                            if s.action in ("申购套利","赎回套利")]
                if sigs:
                    for s in sigs:
                        execute_etf_premium_alert(s)
                        st.info(f"📢 {s.name} {s.premium_pct:+.2f}% → {s.action}")
                else:
                    st.info("当前无跨境ETF折溢价机会")

        st.divider()

        # 配置说明
        with st.expander("📖 配置说明 & 一键安装 crontab"):
            st.markdown("""
### 第一步：选择券商接入方式

| 方式 | 适用场景 | 安装 |
|------|---------|------|
| **easytrader** | 同花顺/华泰/国君等券商客户端 | `pip install easytrader` |
| **QMT（迅投）** | 支持QMT的券商（华泰、国君、中信等） | 向券商申请MiniQMT权限 |

### 第二步：创建配置文件

```bash
# 复制模板
cp modules/auto_trade/broker_config.json.example modules/auto_trade/broker_config.json
cp modules/auto_trade/auto_trade_config.json.example modules/auto_trade/auto_trade_config.json
# 编辑填入真实参数
```

### 第三步：测试连接

```bash
python run_auto_arb.py --live --broker easytrader --strategies repo
# 观察 auto_arb.log 确认连接正常后，再让 crontab 接管
```

### 第四步：安装 crontab 定时任务

```bash
bash setup_crontab.sh
```

自动配置的定时任务：
- `14:48` 逆回购下单（每日尾盘）
- `14:55` 节前货基买入（仅节假日前触发）
- `09:35` ETF价差扫描+下单（早盘稳定后）
- `09:40` 跨境ETF折溢价提醒（仅通知，不自动申购）

### 各策略自动化难度

| 策略 | 自动化 | 说明 |
|------|-------|------|
| 逆回购 | ✅ 全自动 | 简单买单，时间固定 |
| 场内货基 | ✅ 全自动 | 节前触发 |
| 同指数ETF | ✅ 全自动 | 买入低估方 |
| 跨境ETF | ⚠️ 半自动 | 申购需人工，仅发通知 |
| 可转债转股 | ⚠️ 半自动 | 转股申请需券商特殊接口 |
| AH比价 | ⚠️ 半自动 | 中长期配置，不适合频繁自动化 |
| 行业对冲 | ✅ 可自动 | 按Z-score信号买入 |
""")


def main():
    # 侧边栏
    render_sidebar()

    # 分批加载：每次执行 main() 处理一批，不阻塞 UI
    refresh_all_data()

    # 顶部标题
    st.markdown('<h1 class="main-title">沪深股市量化监控分析工具</h1>', unsafe_allow_html=True)

    last = st.session_state.get("last_refresh")
    last_str = last.strftime("%Y-%m-%d %H:%M:%S") if last else "加载中…"
    loaded_n = sum(
        1 for s in st.session_state["stocks"]
        if s in st.session_state.get("cache", {})
        and not st.session_state["cache"][s].get("df", pd.DataFrame()).empty
    )
    total_n = len(st.session_state["stocks"])
    st.caption(
        f"数据更新：{last_str} | 周期：{st.session_state.get('interval_label','日线')} | "
        f"已加载 {loaded_n}/{total_n} 只"
    )

    # 加载进度横幅（非阻塞，仍然渲染 tabs）
    still_loading = _render_load_banner()

    # 展示触发的预警（顶部横幅）
    alerts = load_alerts()
    if alerts:
        latest_alert = alerts[-1]
        ts  = latest_alert.get("timestamp", "")
        msg = latest_alert.get("message", "")
        try:
            alert_time = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
            if (datetime.now() - alert_time).seconds < 300:
                st.warning(f"最新预警：{msg}", icon="⚠️")
        except Exception:
            pass

    # ── 一级导航（侧边栏 radio，rerun 不会重置）─────────────────────
    _nav = st.session_state.get("_nav_page", _NAV_PAGES[0])

    if _nav == "📊 行情监控":
        t1, t2, t3 = st.tabs(["📊 监控总览", "🔍 个股详情", "🌍 全球市场"])
        with t1: page_overview()
        with t2: page_stock_detail()
        with t3: page_global_market()

    elif _nav == "🤖 AI 分析":
        t1, t2, t3, t4 = st.tabs(["🤖 AI预测", "🎯 机会扫描", "🏢 公司报告", "🔬 因子分析"])
        with t1: page_ai_prediction()
        with t2: page_opportunity_scanner()
        with t3: page_company_report()
        with t4: page_factor_analysis()

    elif _nav == "⚖️ 对冲套利":
        page_hedge_arbitrage()

    elif _nav == "⚡ 多策略套利":
        page_multi_arb()

    elif _nav == "💹 量化交易":
        page_quant_trading()

    elif _nav == "📈 策略回测":
        t1, t2 = st.tabs(["📈 回测模块", "📝 交易日志"])
        with t1: page_backtest()
        with t2: page_trade_log()

    elif _nav == "🌐 市场热点":
        t1, t2, t3, t4, t5 = st.tabs(["🔥 板块热点", "💰 资金流向", "🏛️ 政策分析", "📰 新闻资讯", "🆕 新股分析"])
        with t1: page_sector_hotspot()
        with t2: page_sector_flow()
        with t3: page_policy()
        with t4: page_news()
        with t5: page_ipo_analysis()

    elif _nav == "🌍 海外市场":
        t1, t2, t3, t4, t5 = st.tabs(["📦 期货商品", "🇺🇸 美股", "🇭🇰 港股", "🇯🇵 日经", "🇰🇷 韩股"])
        with t1: page_commodities()
        with t2: page_foreign_market("us")
        with t3: page_foreign_market("hk")
        with t4: page_foreign_market("jp")
        with t5: page_foreign_market("kr")

    # ── 自动刷新（已安装 streamlit-autorefresh 时）────────────────
    interval_min = st.session_state["params"].get("refresh_interval", 5)
    try:
        from streamlit_autorefresh import st_autorefresh
        # 后台仍在加载时用 5s 间隔推进；否则用用户设定的周期刷新行情
        _refresh_ms = 5_000 if still_loading else interval_min * 60 * 1000
        st_autorefresh(interval=_refresh_ms, key="auto_refresh")
    except ImportError:
        # 没有 autorefresh 插件：加载完成前不主动 rerun，避免打断操作
        if not still_loading:
            st.sidebar.caption("提示：安装 streamlit-autorefresh 可启用自动刷新")


if __name__ == "__main__":
    main()
