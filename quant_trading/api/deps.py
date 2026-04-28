# -*- coding: utf-8 -*-
"""
FastAPI 依赖注入：提供全局引擎上下文
"""
from typing import Optional


class EngineContext:
    broker        = None
    market_data   = None
    strategies:   dict = {}
    risk_manager  = None
    order_manager = None
    exec_engine   = None
    pnl_tracker   = None
    attribution   = None
    loss_analyzer = None
    ai_optimizer  = None


_ctx: Optional[EngineContext] = None


def set_engine_ctx(ctx: EngineContext):
    global _ctx
    _ctx = ctx


def get_engine_ctx() -> EngineContext:
    return _ctx
