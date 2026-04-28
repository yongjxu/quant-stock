# -*- coding: utf-8 -*-
"""
轻量本地 KV 缓存（内存 TTL，避免重复 HTTP 请求）
"""
import threading
import time
from typing import Any, Optional


class KVCache:
    def __init__(self, default_ttl: int = 30):
        self._store: dict[str, tuple[Any, float]] = {}
        self._lock  = threading.Lock()
        self._ttl   = default_ttl

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            val, exp = entry
            if time.time() > exp:
                del self._store[key]
                return None
            return val

    def set(self, key: str, val: Any, ttl: int = None):
        with self._lock:
            self._store[key] = (val, time.time() + (ttl or self._ttl))

    def delete(self, key: str):
        with self._lock:
            self._store.pop(key, None)

    def clear(self):
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        return len(self._store)


_global_cache = KVCache()


def get_cache() -> KVCache:
    return _global_cache
