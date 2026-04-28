# -*- coding: utf-8 -*-
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional
from api.deps import get_engine_ctx

router = APIRouter(prefix="/strategies", tags=["策略管理"])


class ParamUpdate(BaseModel):
    params: dict


@router.get("/")
def list_strategies(ctx=Depends(get_engine_ctx)):
    """列出所有策略及其状态"""
    return [
        {
            "name":    name,
            "enabled": strat.is_enabled,
            "params":  strat.cfg,
        }
        for name, strat in ctx.strategies.items()
    ]


@router.post("/{name}/start")
def start_strategy(name: str, ctx=Depends(get_engine_ctx)):
    strat = ctx.strategies.get(name)
    if not strat:
        raise HTTPException(404, f"策略 {name} 不存在")
    strat.start()
    return {"status": "started", "name": name}


@router.post("/{name}/stop")
def stop_strategy(name: str, ctx=Depends(get_engine_ctx)):
    strat = ctx.strategies.get(name)
    if not strat:
        raise HTTPException(404, f"策略 {name} 不存在")
    strat.stop()
    return {"status": "stopped", "name": name}


@router.put("/{name}/params")
def update_params(name: str, body: ParamUpdate, ctx=Depends(get_engine_ctx)):
    strat = ctx.strategies.get(name)
    if not strat:
        raise HTTPException(404, f"策略 {name} 不存在")
    strat.update_params(body.params)
    return {"status": "updated", "name": name, "params": body.params}


@router.get("/{name}/params")
def get_params(name: str, ctx=Depends(get_engine_ctx)):
    strat = ctx.strategies.get(name)
    if not strat:
        raise HTTPException(404, f"策略 {name} 不存在")
    return strat.cfg
