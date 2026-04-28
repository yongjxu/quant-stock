# -*- coding: utf-8 -*-
"""
结构化日志模块（JSON 格式，全链路可追踪）
基于 loguru，支持文件轮转、多级别过滤。
"""
import sys
from pathlib import Path
from typing import Optional

from loguru import logger as _loguru


class _StructuredLogger:
    """
    对 loguru 的轻量封装，每次调用自动附加 module 字段。
    用法：
        log = get_logger("order_manager")
        log.info("order_placed", order_id="O123", price=10.5)
    """

    def __init__(self, module: str):
        self._module = module

    def _log(self, level: str, msg: str, **kwargs):
        extra = {"module": self._module, **kwargs}
        _loguru.opt(depth=2).bind(**extra).log(level, msg)

    def debug(self, msg: str, **kwargs):   self._log("DEBUG", msg, **kwargs)
    def info(self, msg: str, **kwargs):    self._log("INFO",  msg, **kwargs)
    def warning(self, msg: str, **kwargs): self._log("WARNING", msg, **kwargs)
    def error(self, msg: str, **kwargs):   self._log("ERROR", msg, **kwargs)
    def critical(self, msg: str, **kwargs): self._log("CRITICAL", msg, **kwargs)


_initialized = False


def init_logging(level: str = "INFO",
                 fmt: str = "json",
                 log_file: str = "logs/trading.log",
                 rotation: str = "1 day",
                 retention: str = "30 days"):
    global _initialized
    if _initialized:
        return

    _loguru.remove()

    if fmt == "json":
        json_fmt = (
            '{{"time":"{time:YYYY-MM-DD HH:mm:ss.SSS}",'
            '"level":"{level}",'
            '"module":"{extra[module]}",'
            '"msg":"{message}",'
            '"extra":{extra}}}'
        )
        stderr_fmt = (
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level:<7}</level> | "
            "<cyan>{extra[module]}</cyan> - {message}"
        )
    else:
        json_fmt = stderr_fmt = (
            "{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {extra[module]} | {message}"
        )

    _loguru.configure(extra={"module": "system"})

    _loguru.add(sys.stderr, level=level, format=stderr_fmt, colorize=True)

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    _loguru.add(
        log_file,
        level=level,
        format=json_fmt,
        rotation=rotation,
        retention=retention,
        encoding="utf-8",
    )

    _initialized = True


def get_logger(module: str) -> _StructuredLogger:
    if not _initialized:
        init_logging()
    return _StructuredLogger(module)
