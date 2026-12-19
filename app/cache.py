from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class CacheEntry:
    value: Any
    expires_at: float


class ResponseCache:
    def __init__(self, enabled: bool = True, ttl_seconds: int = 900, max_entries: int = 2048) -> None:
        self.enabled = enabled
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self._data: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()

    @staticmethod
    def build_key(payload: dict[str, Any]) -> str:
        # Включає все, що впливає на відповідь: provider, model, prompt_version,
        # temperature, messages/query, facts_digest, tool_schema тощо.
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str, *, fresh: bool = False) -> tuple[bool, Any]:
        if not self.enabled or fresh:
            return False, None
        now = time.monotonic()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return False, None
            if entry.expires_at <= now:
                del self._data[key]
                return False, None
            return True, entry.value

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            if len(self._data) >= self.max_entries:
                # Видаляємо найближчий до протухання запис
                oldest_key = min(self._data, key=lambda k: self._data[k].expires_at)
                del self._data[oldest_key]
            self._data[key] = CacheEntry(value=value, expires_at=now + self.ttl_seconds)