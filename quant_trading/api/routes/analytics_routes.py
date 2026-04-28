# -*- coding: utf-8 -*-
from fastapi import APIRouter, Depends
from typing import Optional
from api.deps import get_engine_ctx

router = APIRouter(prefix="/analytics", tags=["收益分析"])


@router.get("/summary")
def get_summary(ctx=Depends(get_engine_ctx)):
    """总体损益概览"""
    return ctx.pnl_tracker.get_summary()


@router.get("/pnl")
def get_pnl(period: str = "month", ctx=Depends(get_engine_ctx)):
    """按周期汇总：day / week / month / all"""
    return ctx.pnl_tracker.get_period_pnl(period)


@router.get("/pnl/daily")
def get_daily_pnl(date: Optional[str] = None, ctx=Depends(get_engine_ctx)):
    """当日/指定日期损益明细"""
    return ctx.pnl_tracker.get_daily_pnl(date)


@router.get("/pnl/strategy")
def get_strategy_breakdown(days: int = 30, ctx=Depends(get_engine_ctx)):
    """各策略收益拆分"""
    return ctx.pnl_tracker.get_strategy_breakdown(days)


@router.get("/attribution")
def get_attribution(start: Optional[str] = None, end: Optional[str] = None,
                    ctx=Depends(get_engine_ctx)):
    """收益归因（by策略/标的/来源类型）"""
    return ctx.attribution.get_attribution(start, end)


@router.get("/attribution/trades")
def get_trade_attribution(date: Optional[str] = None, ctx=Depends(get_engine_ctx)):
    """每笔成交归因"""
    return ctx.attribution.get_trade_attribution(date)


@router.get("/loss")
def get_loss_report(ctx=Depends(get_engine_ctx)):
    """生成并返回今日损失分析报告"""
    return ctx.loss_analyzer.run_daily_analysis()


@router.get("/loss/history")
def get_loss_history():
    """读取历史损失报告文件列表"""
    from pathlib import Path
    import json
    report_dir = Path("data/reports")
    files = sorted(report_dir.glob("loss_report_*.json"), reverse=True)
    result = []
    for f in files[:30]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            result.append({
                "date":       data.get("date"),
                "total_loss": data.get("total_loss_cny", 0),
                "summary":    data.get("summary", ""),
                "file":       f.name,
            })
        except Exception:
            pass
    return result
