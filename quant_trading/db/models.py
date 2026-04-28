# -*- coding: utf-8 -*-
"""
SQLAlchemy ORM 数据模型
默认 SQLite，支持 MySQL / PostgreSQL（只需改 DATABASE_URL）
"""
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, Integer, String, Text,
    ForeignKey, Index, UniqueConstraint
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


# ── 订单表 ────────────────────────────────────────────────────
class Order(Base):
    __tablename__ = "orders"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    order_id      = Column(String(64), unique=True, nullable=False, index=True)
    broker_order_id = Column(String(64), index=True)   # 券商返回的委托编号
    strategy      = Column(String(32), nullable=False, index=True)
    symbol        = Column(String(16), nullable=False)
    side          = Column(String(8))    # BUY / SELL / APPLY / REDEEM
    order_type    = Column(String(16))   # LIMIT / MARKET / REPO
    price         = Column(Float)        # 委托价格（逆回购=利率）
    qty           = Column(Float)        # 委托数量（份/张/手）
    filled_qty    = Column(Float, default=0.0)
    filled_amount = Column(Float, default=0.0)
    avg_fill_price = Column(Float)
    status        = Column(String(16), default="PENDING")
    # PENDING / SUBMITTED / PARTIAL / FILLED / CANCELLED / REJECTED
    reject_reason = Column(String(256))
    slippage      = Column(Float, default=0.0)  # 实际成交 vs 目标价差
    fee           = Column(Float, default=0.0)
    created_at    = Column(DateTime, default=datetime.now, index=True)
    updated_at    = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    trades = relationship("Trade", back_populates="order")

    __table_args__ = (
        Index("ix_orders_strategy_date", "strategy", "created_at"),
    )


# ── 成交表 ────────────────────────────────────────────────────
class Trade(Base):
    __tablename__ = "trades"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    trade_id    = Column(String(64), unique=True, nullable=False, index=True)
    order_id    = Column(String(64), ForeignKey("orders.order_id"), index=True)
    strategy    = Column(String(32), nullable=False, index=True)
    symbol      = Column(String(16), nullable=False)
    side        = Column(String(8))
    qty         = Column(Float)
    price       = Column(Float)
    amount      = Column(Float)   # qty * price
    fee         = Column(Float, default=0.0)
    net_amount  = Column(Float)   # amount + fee（买入为负，卖出为正）
    traded_at   = Column(DateTime, default=datetime.now, index=True)

    order = relationship("Order", back_populates="trades")


# ── 持仓表 ────────────────────────────────────────────────────
class Position(Base):
    __tablename__ = "positions"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    symbol      = Column(String(16), nullable=False, unique=True, index=True)
    strategy    = Column(String(32))
    name        = Column(String(64))
    qty         = Column(Float, default=0.0)
    cost_price  = Column(Float, default=0.0)     # 持仓均价
    market_price = Column(Float, default=0.0)
    market_value = Column(Float, default=0.0)
    unrealized_pnl = Column(Float, default=0.0)
    updated_at  = Column(DateTime, default=datetime.now, onupdate=datetime.now)


# ── 每日损益表 ────────────────────────────────────────────────
class DailyPnL(Base):
    __tablename__ = "daily_pnl"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    date          = Column(String(10), nullable=False, index=True)   # YYYY-MM-DD
    strategy      = Column(String(32), nullable=False, index=True)
    symbol        = Column(String(16), index=True)
    realized_pnl  = Column(Float, default=0.0)
    unrealized_pnl = Column(Float, default=0.0)
    total_pnl     = Column(Float, default=0.0)
    turnover      = Column(Float, default=0.0)   # 当日交易额
    fee           = Column(Float, default=0.0)
    trade_count   = Column(Integer, default=0)
    capital_used  = Column(Float, default=0.0)
    capital_util  = Column(Float, default=0.0)   # 资金利用率（0~1）
    created_at    = Column(DateTime, default=datetime.now)

    __table_args__ = (
        UniqueConstraint("date", "strategy", "symbol", name="uq_daily_pnl"),
    )


# ── 损失归因记录 ──────────────────────────────────────────────
class LossRecord(Base):
    __tablename__ = "loss_records"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    date        = Column(String(10), nullable=False, index=True)
    loss_type   = Column(String(32), nullable=False)
    # slippage / missed_opportunity / data_delay / fee / idle_capital / strategy_fail
    strategy    = Column(String(32))
    symbol      = Column(String(16))
    amount_cny  = Column(Float, default=0.0)   # 损失金额（元）
    detail      = Column(Text)                 # JSON 详情
    order_id    = Column(String(64))
    created_at  = Column(DateTime, default=datetime.now)

    __table_args__ = (
        Index("ix_loss_date_type", "date", "loss_type"),
    )


# ── 策略运行快照 ──────────────────────────────────────────────
class StrategyLog(Base):
    __tablename__ = "strategy_logs"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    strategy    = Column(String(32), nullable=False, index=True)
    event       = Column(String(32))   # SIGNAL / TRADE / STOP / PARAM_CHANGE
    symbol      = Column(String(16))
    detail      = Column(Text)         # JSON
    created_at  = Column(DateTime, default=datetime.now, index=True)


# ── AI 优化建议记录 ───────────────────────────────────────────
class AiSuggestion(Base):
    __tablename__ = "ai_suggestions"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    date        = Column(String(10), nullable=False, index=True)
    provider    = Column(String(32))
    model       = Column(String(64))
    suggestion_type = Column(String(32))   # param / weight / switch
    strategy    = Column(String(32))
    param_key   = Column(String(64))
    value_from  = Column(Text)
    value_to    = Column(Text)
    reasoning   = Column(Text)
    applied     = Column(Boolean, default=False)
    applied_at  = Column(DateTime)
    created_at  = Column(DateTime, default=datetime.now)


# ── 资金流水 ──────────────────────────────────────────────────
class CapitalFlow(Base):
    __tablename__ = "capital_flows"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    timestamp   = Column(DateTime, default=datetime.now, index=True)
    total_asset = Column(Float)
    cash        = Column(Float)
    market_value = Column(Float)
    daily_pnl   = Column(Float)
    cum_pnl     = Column(Float)
    drawdown    = Column(Float)
