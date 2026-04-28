# -*- coding: utf-8 -*-
from fastapi import APIRouter, Depends
from api.deps import get_engine_ctx

router = APIRouter(prefix="/positions", tags=["持仓资金"])


@router.get("/")
def get_positions(ctx=Depends(get_engine_ctx)):
    positions = ctx.broker.get_positions()
    return [
        {
            "symbol":          p.symbol,
            "name":            p.name,
            "qty":             p.qty,
            "available_qty":   p.available_qty,
            "cost_price":      round(p.cost_price, 4),
            "market_price":    round(p.market_price, 4),
            "market_value":    round(p.market_value, 2),
            "unrealized_pnl":  round(p.unrealized_pnl, 2),
        }
        for p in positions
    ]


@router.get("/balance")
def get_balance(ctx=Depends(get_engine_ctx)):
    b = ctx.broker.get_balance()
    return {
        "cash":          round(b.cash, 2),
        "market_value":  round(b.market_value, 2),
        "total_asset":   round(b.total_asset, 2),
        "available":     round(b.available, 2),
        "frozen":        round(b.frozen, 2),
    }
