# -*- coding: utf-8 -*-
from fastapi import APIRouter, Depends, HTTPException
from api.deps import get_engine_ctx

router = APIRouter(prefix="/ai", tags=["AI优化"])


@router.get("/suggest/params")
def get_param_suggestions(ctx=Depends(get_engine_ctx)):
    """获取AI参数优化建议（实时调用）"""
    return ctx.ai_optimizer.get_param_suggest()


@router.get("/suggest/weights")
def get_weight_suggestions(ctx=Depends(get_engine_ctx)):
    """获取策略权重调整建议"""
    return ctx.ai_optimizer.get_strategy_weight()


@router.get("/suggest/switch")
def get_switch_suggestions(ctx=Depends(get_engine_ctx)):
    """获取策略开关建议"""
    return ctx.ai_optimizer.get_switch_suggest()


@router.get("/suggestions/pending")
def list_pending_suggestions(ctx=Depends(get_engine_ctx)):
    """查看待审批的AI建议"""
    return ctx.ai_optimizer.get_pending_suggestions()


@router.post("/suggestions/{id}/apply")
def apply_suggestion(id: int, ctx=Depends(get_engine_ctx)):
    """将AI建议应用到策略参数"""
    ok = ctx.ai_optimizer.apply_suggestion(id)
    if not ok:
        raise HTTPException(400, "建议不存在或已应用")
    return {"status": "applied", "suggestion_id": id}
