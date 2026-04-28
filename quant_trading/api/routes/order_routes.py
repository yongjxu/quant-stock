# -*- coding: utf-8 -*-
from fastapi import APIRouter, Depends, HTTPException
from api.deps import get_engine_ctx
from db.database import get_session
from db.models import Order, Trade

router = APIRouter(prefix="/orders", tags=["委托成交"])


@router.get("/")
def get_orders(date: str = None, ctx=Depends(get_engine_ctx)):
    with get_session() as s:
        q = s.query(Order).order_by(Order.created_at.desc())
        if date:
            q = q.filter(Order.created_at >= f"{date} 00:00:00",
                         Order.created_at <= f"{date} 23:59:59")
        rows = q.limit(200).all()
        return [
            {
                "order_id":   r.order_id,
                "strategy":   r.strategy,
                "symbol":     r.symbol,
                "side":       r.side,
                "price":      r.price,
                "qty":        r.qty,
                "filled_qty": r.filled_qty,
                "status":     r.status,
                "slippage":   r.slippage,
                "fee":        r.fee,
                "created_at": str(r.created_at),
            }
            for r in rows
        ]


@router.delete("/{order_id}")
def cancel_order(order_id: str, ctx=Depends(get_engine_ctx)):
    ok = ctx.order_manager.cancel(order_id)
    if not ok:
        raise HTTPException(400, "撤单失败，订单不存在或已完成")
    return {"status": "cancelled", "order_id": order_id}


@router.get("/trades")
def get_trades(date: str = None):
    with get_session() as s:
        q = s.query(Trade).order_by(Trade.traded_at.desc())
        if date:
            q = q.filter(Trade.traded_at >= f"{date} 00:00:00",
                         Trade.traded_at <= f"{date} 23:59:59")
        rows = q.limit(500).all()
        return [
            {
                "trade_id":  r.trade_id,
                "strategy":  r.strategy,
                "symbol":    r.symbol,
                "side":      r.side,
                "qty":       r.qty,
                "price":     r.price,
                "amount":    r.amount,
                "fee":       r.fee,
                "traded_at": str(r.traded_at),
            }
            for r in rows
        ]
