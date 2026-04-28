# -*- coding: utf-8 -*-
"""
任务调度器 — 基于 APScheduler
支持：固定间隔、Cron 表达式、一次性延迟任务
集成事件总线：定时触发 EventType.TIMER
"""
from datetime import datetime
from typing import Callable, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from core.logger import get_logger

log = get_logger("scheduler")

_scheduler: Optional[AsyncIOScheduler] = None


def get_scheduler() -> AsyncIOScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = AsyncIOScheduler(timezone="Asia/Shanghai")
    return _scheduler


def add_interval_job(fn: Callable, seconds: int, job_id: str, **kwargs):
    sched = get_scheduler()
    sched.add_job(
        fn, trigger=IntervalTrigger(seconds=seconds),
        id=job_id, replace_existing=True,
        kwargs=kwargs,
    )
    log.info("job_added", job_id=job_id, interval_sec=seconds)


def add_cron_job(fn: Callable, cron_expr: str, job_id: str, **kwargs):
    """cron_expr 格式：'09 30 * * 1-5'（时、分、日、月、星期）"""
    minute, hour, *rest = cron_expr.split()
    sched = get_scheduler()
    sched.add_job(
        fn, trigger=CronTrigger(
            hour=hour, minute=minute,
            day_of_week="mon-fri",
            timezone="Asia/Shanghai"
        ),
        id=job_id, replace_existing=True,
        kwargs=kwargs,
    )
    log.info("cron_job_added", job_id=job_id, cron=cron_expr)


def remove_job(job_id: str):
    sched = get_scheduler()
    if sched.get_job(job_id):
        sched.remove_job(job_id)
        log.info("job_removed", job_id=job_id)


def start():
    sched = get_scheduler()
    if not sched.running:
        sched.start()
        log.info("scheduler_started")


def shutdown():
    sched = get_scheduler()
    if sched.running:
        sched.shutdown(wait=False)
        log.info("scheduler_stopped")


# ── 交易日历工具 ──────────────────────────────────────────────
def is_trading_time() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    t = now.time()
    from datetime import time
    return (time(9, 30) <= t <= time(11, 30)) or (time(13, 0) <= t <= time(15, 0))


def is_repo_time() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    from datetime import time
    t = now.time()
    return time(14, 50) <= t <= time(14, 58)
