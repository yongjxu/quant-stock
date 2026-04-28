# -*- coding: utf-8 -*-
"""全局配置文件 - 所有可调参数的统一管理"""

# 默认监控股票列表
DEFAULT_STOCKS = [
    "600519.SS",  # 贵州茅台
    "000858.SZ",  # 五粮液
    "300750.SZ",  # 宁德时代
    "600036.SS",  # 招商银行
]

# 全球市场指数配置
GLOBAL_INDICES = {
    "恒生指数":   "^HSI",
    "恒生科技":   "^HSTECH",
    "标普500":    "^GSPC",
    "纳斯达克":   "^IXIC",
    "道琼斯":     "^DJI",
    "日经225":    "^N225",
    "韩国KOSPI":  "^KS11",
}

# 默认策略参数（可通过界面调整）
DEFAULT_PARAMS = {
    # 数据刷新
    "refresh_interval":       5,      # 数据刷新频率（分钟）

    # 趋势回调参数
    "pullback_min":           0.05,   # 健康回调最小幅度 5%
    "pullback_max":           0.10,   # 健康回调最大幅度 10%

    # 量能参数
    "volume_amplify":         1.2,    # 量能放大阈值（相对5日均量）

    # 突破参数
    "breakout_pullback":      0.30,   # 突破后最大回踩幅度（相对突破幅度的30%）
    "rebound_price_change":   0.015,  # 反弹最小价格变化（1.5%）

    # 超卖阈值
    "oversold_rsi":           25,     # 超卖RSI阈值
    "oversold_cci":          -120,    # 超卖CCI阈值
    "oversold_ma60_pct":      0.15,   # 超跌MA60百分比（跌破MA60的15%）

    # 震荡区间阈值
    "oscillation_kdj_low":    30,     # 震荡区间KDJ低阈值
    "oscillation_kdj_high":   70,     # 震荡区间KDJ高阈值
    "oscillation_cci_low":   -100,    # 震荡区间CCI低阈值
    "oscillation_cci_high":   100,    # 震荡区间CCI高阈值

    # 止损止盈
    "stop_loss_pct":          0.08,   # 止损比例（8%）
    "take_profit_pct":        0.15,   # 止盈比例（15%）
}

# 数据配置
DATA_CONFIG = {
    "lookback_period":  "1y",   # 历史数据回溯周期
    "min_data_points":   60,    # 最小有效数据点数
    "retry_count":        3,    # 失败重试次数
    "retry_delay":        2,    # 重试间隔（秒）
}

# 颜色主题
COLORS = {
    "buy":        "#00C851",
    "sell":       "#FF4444",
    "watch":      "#FFBB33",
    "hold":       "#33B5E5",
    "stop_loss":  "#FF0000",
    "take_profit":"#00FF88",
    "neutral":    "#AAAAAA",
    "up":         "#FF4B4B",
    "down":       "#26A69A",
}

# 信号类型映射
SIGNAL_TEXT = {
    "BUY":         "买入",
    "SELL":        "卖出",
    "WATCH":       "观望",
    "HOLD":        "持有",
    "STOP_LOSS":   "止损",
    "TAKE_PROFIT": "止盈",
}

# 行情类型映射
MARKET_TYPE_TEXT = {
    "UPTREND":     "上升趋势",
    "DOWNTREND":   "下降趋势",
    "OSCILLATION": "震荡行情",
    "REBOUND":     "反弹行情",
    "BREAKOUT":    "突破行情",
    "OVERSOLD":    "超跌行情",
}

# ══════════════════════════════════════════════════════════════════
# 多市场配置
# ══════════════════════════════════════════════════════════════════

MARKET_SYMBOLS = {
    "us": [
        "AAPL",   # 苹果
        "MSFT",   # 微软
        "NVDA",   # 英伟达
        "GOOGL",  # 谷歌
        "AMZN",   # 亚马逊
        "META",   # Meta
        "TSLA",   # 特斯拉
        "SMCI",   # 超微电脑
    ],
    "hk": [
        "0700.HK",  # 腾讯
        "9988.HK",  # 阿里巴巴
        "1810.HK",  # 小米
        "0005.HK",  # 汇丰控股
        "0941.HK",  # 中国移动
        "0388.HK",  # 香港交易所
        "3690.HK",  # 美团
        "9618.HK",  # 京东
    ],
    "jp": [
        "7203.T",  # 丰田
        "6758.T",  # 索尼
        "9984.T",  # 软银
        "8306.T",  # 三菱UFJ
        "6861.T",  # 基恩士
        "7974.T",  # 任天堂
        "6098.T",  # 瑞可利
        "4063.T",  # 信越化学
    ],
    "kr": [
        "005930.KS",  # 三星电子
        "000660.KS",  # SK海力士
        "035420.KS",  # NAVER
        "207940.KS",  # 三星生物
        "006400.KS",  # 三星SDI
        "005380.KS",  # 现代汽车
        "035720.KS",  # Kakao
        "051910.KS",  # LG化学
    ],
}

MARKET_CURRENCY = {
    "ashare": "¥",
    "us":     "$",
    "hk":     "HK$",
    "jp":     "¥",
    "kr":     "₩",
}

MARKET_NAME = {
    "ashare": "沪深A股",
    "us":     "美股",
    "hk":     "港股",
    "jp":     "日经",
    "kr":     "韩股",
}

# 数据服务地址
DATA_SERVICE_URL = "http://localhost:8001"
