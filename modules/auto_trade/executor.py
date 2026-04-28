# -*- coding: utf-8 -*-
"""
各套利策略的自动执行逻辑

每个 execute_* 函数：
  - 接收 broker 和 signal 对象
  - 执行风险检查
  - 下单并记录
  - 返回 OrderResult 列表

逆回购特别说明：
  - 代码：204001（上交所GC001）/ 131810（深交所R-001）
  - "价格" = 委托利率（年化%），如 3.0 代表年化3%
  - "数量" = 手数，1手 = 1000元面值
  - 最低下单：100手 = 10万元
  - 必须在 14:48~15:00 下单，15:00 收盘
"""
import logging
from typing import Optional

from .broker import BaseBroker, OrderResult
from .risk_guard import check_duplicate, check_daily_limit, record_execution

logger = logging.getLogger(__name__)


# ── 配置 ─────────────────────────────────────────────────────────
RISK_CFG = {}   # 由 run_auto_arb.py 注入

# 逆回购默认委托利率（比市价稍低确保成交）
REPO_BID_DISCOUNT = 0.1   # 低于估算利率 0.1% 挂单，快速成交


def _cny_to_repo_lots(amount_cny: float) -> int:
    """元 → 逆回购手数（每手1000元，最小100手）"""
    lots = int(amount_cny / 1000)
    return max(lots, 100)  # 最少100手=10万元


def _cny_to_etf_lots(amount_cny: float, price: float) -> int:
    """元 → ETF手数（每手100股）"""
    if price <= 0:
        return 0
    shares = int(amount_cny / price / 100) * 100
    return max(shares, 100)


# ── 逆回购 ────────────────────────────────────────────────────────
def execute_repo(broker: BaseBroker, signal, amount_cny: float = 100_000) -> list[OrderResult]:
    """
    自动买入场内逆回购（上交所GC001 或 深交所R-001）。
    signal: RepoMMFSignal（signal_type=="逆回购"）
    amount_cny: 投入金额（元），需 ≥ 10万
    """
    results = []

    # 优先上交所 GC001，流动性更好
    repo_orders = [
        ("204001.SS", "上交所GC001", "SH"),
        # ("131810.SZ", "深交所R-001", "SZ"),  # 需要深市持仓作抵押
    ]

    ok, reason = check_daily_limit("repo", amount_cny, RISK_CFG)
    if not ok:
        logger.warning(f"[executor] 逆回购被风控拦截: {reason}")
        return [OrderResult(success=False, code="204001.SS", action="buy", msg=reason)]

    for code, name, exchange in repo_orders:
        if check_duplicate("repo", code, window_min=60):
            continue

        lots = _cny_to_repo_lots(amount_cny)
        # 委托利率：用估算值略微打折，确保成交（竞价机制，价格=利率）
        bid_rate = max(signal.expected_yield - REPO_BID_DISCOUNT, 0.5)

        logger.info(f"[executor] 买入逆回购 {name}({code}) "
                    f"{lots}手={lots*1000:.0f}元 利率{bid_rate:.2f}%")

        r = broker.buy(
            code  = code,
            price = round(bid_rate, 2),
            amount= lots,
            remark= f"逆回购套利 预期年化{signal.expected_yield:.1f}% 计息{signal.actual_days}天",
        )
        results.append(r)

        if r.success:
            record_execution(
                strategy      = "repo",
                strategy_type = "repo",
                code          = code,
                action        = "buy",
                amount_cny    = lots * 1000,
                detail        = f"利率{bid_rate:.2f}% 计息{signal.actual_days}天",
            )
    return results


# ── 场内货币基金 ──────────────────────────────────────────────────
def execute_mmf(broker: BaseBroker, signal, amount_cny: float = 10_000) -> list[OrderResult]:
    """
    节假日前买入场内货基（511990华宝现金添益 / 511880银华日利）。
    """
    results = []
    mmf_codes = [("511990.SS", "华宝现金添益"), ("511880.SS", "银华日利")]

    ok, reason = check_daily_limit("mmf", amount_cny, RISK_CFG)
    if not ok:
        logger.warning(f"[executor] 货基被风控拦截: {reason}")
        return [OrderResult(success=False, code="511990.SS", action="buy", msg=reason)]

    for code, name in mmf_codes[:1]:   # 只买流动性最好的一只
        if check_duplicate("mmf", code, window_min=120):
            continue

        # 货基价格约 ¥1.000，每手100份
        price  = 1.000
        shares = _cny_to_etf_lots(amount_cny, price)

        logger.info(f"[executor] 买入货基 {name}({code}) {shares}份 ≈{shares*price:.0f}元")

        r = broker.buy(
            code  = code,
            price = price,
            amount= shares,
            remark= f"货基套利 节前+{signal.actual_days-1}天利息",
        )
        results.append(r)
        if r.success:
            record_execution("mmf", "mmf", code, "buy", shares * price,
                             f"节前{signal.actual_days-1}个节假日计息")
    return results


# ── 同指数 ETF 价差 ────────────────────────────────────────────────
def execute_etf_spread(broker: BaseBroker, signal, amount_cny: float = 20_000) -> list[OrderResult]:
    """
    买入同指数中落后（低估）的 ETF。
    注意：卖出高估方需要持有或融券，普通账户只做买入方。
    """
    results = []

    ok, reason = check_daily_limit("etf", amount_cny, RISK_CFG)
    if not ok:
        logger.warning(f"[executor] ETF价差被风控拦截: {reason}")
        return [OrderResult(success=False, code=signal.buy_code, action="buy", msg=reason)]

    if check_duplicate("etf_spread", signal.buy_code, window_min=240):
        return [OrderResult(success=False, code=signal.buy_code, action="buy",
                            msg="4小时内已执行过相同ETF")]

    shares = _cny_to_etf_lots(amount_cny, signal.buy_price)
    logger.info(f"[executor] 买入ETF {signal.buy_name}({signal.buy_code}) "
                f"¥{signal.buy_price} × {shares}股")

    r = broker.buy(
        code  = signal.buy_code,
        price = signal.buy_price,
        amount= shares,
        remark= f"{signal.index_name}价差套利 偏离{signal.spread_pct:.3f}%",
    )
    results.append(r)
    if r.success:
        record_execution("etf_spread", "etf", signal.buy_code, "buy",
                         shares * signal.buy_price,
                         f"指数{signal.index_name} 偏离{signal.spread_pct:.3f}%")
    return results


# ── 跨境ETF（半自动提示，不自动申购） ─────────────────────────────
def execute_etf_premium_alert(signal) -> str:
    """
    跨境ETF申购/赎回需人工操作（申购涉及一篮子成分股），
    此函数仅生成操作指令文本并记录，不自动下单。
    """
    msg = (f"[人工操作提醒] {signal.name}\n"
           f"  操作：{signal.action}\n"
           f"  折溢价：{signal.premium_pct:+.2f}%  净利估算：{signal.profit_est:.2f}%\n"
           f"  场内价：¥{signal.etf_price:.4f}  估算净值：¥{signal.est_nav:.4f}\n"
           f"  {signal.reason}")
    logger.info(msg)
    record_execution("etf_premium", "etf", signal.etf_code, signal.action,
                     0, signal.reason[:100])
    return msg
