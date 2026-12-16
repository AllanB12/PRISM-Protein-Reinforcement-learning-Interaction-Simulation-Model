"""SQLite cache for search results, paper metadata, and extracted properties.

Speeds up repeat lookups, cuts requests to Google Scholar (fewer blocks), and makes
results repeatable. Configure with:
  PRISM_CACHE_PATH      - SQLite file (default: <project>/.cache/literature.sqlite); "off" disables
  PRISM_CACHE_TTL_DAYS  - entry lifetime in days (default: 30)
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path(__file__).resolve().parents[2] / ".cache" / "literature.sqlite"


class Cache:
    def __init__(self, path: str | Path | None, ttl_days: float = 30):
        self.path = Path(path) if path else None
        self.ttl_seconds = ttl_days * 86400
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS cache ("
                    " namespace TEXT, key TEXT, value TEXT, created REAL,"
                    " PRIMARY KEY (namespace, key))"
                )

    def _connect(self) -> sqlite3.Connection:
        # A fresh connection per call keeps this safe to use from worker threads.
        return sqlite3.connect(self.path, timeout=30)

    def get(self, namespace: str, key: str) -> Any | None:
        if not self.path:
            return None
        with self._connect() as db:
            row = db.execute(
                "SELECT value, created FROM cache WHERE namespace = ? AND key = ?", (namespace, key)
            ).fetchone()
        if row is None or time.time() - row[1] > self.ttl_seconds:
            return None
        return json.loads(row[0])

    def set(self, namespace: str, key: str, value: Any) -> None:
        if not self.path:
            return
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
                (namespace, key, json.dumps(value), time.time()),
            )

    def clear(self) -> None:
        if self.path:
            with self._connect() as db:
                db.execute("DELETE FROM cache")


_cache: Cache | None = None


def get_cache() -> Cache:
    global _cache
    if _cache is None:
        path = os.getenv("PRISM_CACHE_PATH", str(DEFAULT_PATH))
        _cache = Cache(None if path.lower() == "off" else path, float(os.getenv("PRISM_CACHE_TTL_DAYS", "30")))
    return _cache


def set_cache(cache: Cache) -> None:
    """Replace the process-wide cache (e.g. Cache(None) to disable, or a temp file in tests)."""
    global _cache
    _cache = cache
