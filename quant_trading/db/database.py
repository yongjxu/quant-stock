# -*- coding: utf-8 -*-
"""
数据库连接与会话管理
默认 SQLite，支持 MySQL/PostgreSQL（修改 DATABASE_URL 即可）
"""
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from db.models import Base

_engine = None
_SessionLocal = None


def _build_url(cfg: dict) -> str:
    db_type = cfg.get("type", "sqlite")
    if db_type == "sqlite":
        path = cfg.get("path", "data/trading.db")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path}"
    elif db_type == "mysql":
        u, p = cfg["user"], cfg["password"]
        h, port, name = cfg["host"], cfg.get("port", 3306), cfg["name"]
        return f"mysql+pymysql://{u}:{p}@{h}:{port}/{name}?charset=utf8mb4"
    elif db_type == "postgresql":
        u, p = cfg["user"], cfg["password"]
        h, port, name = cfg["host"], cfg.get("port", 5432), cfg["name"]
        return f"postgresql+psycopg2://{u}:{p}@{h}:{port}/{name}"
    else:
        raise ValueError(f"不支持的数据库类型: {db_type}")


def init_db(cfg: dict = None):
    global _engine, _SessionLocal

    if cfg is None:
        cfg = {"type": "sqlite", "path": "data/trading.db"}

    url = _build_url(cfg)
    connect_args = {"check_same_thread": False} if "sqlite" in url else {}

    _engine = create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
        echo=False,
    )
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(_engine)

    from core.logger import get_logger
    get_logger("db").info("db_initialized", url=url.split("@")[-1] if "@" in url else url)


def get_engine():
    if _engine is None:
        init_db()
    return _engine


@contextmanager
def get_session() -> Generator[Session, None, None]:
    if _SessionLocal is None:
        init_db()
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_health() -> bool:
    try:
        with get_session() as s:
            s.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
