from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DEFAULT_LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "app.jsonl"
_FORBIDDEN_FIELDS = frozenset(
    {"api_key", "key", "prompt", "query", "text", "facts", "messages", "secret", "authorization"}
)
_STD_LOG_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
    }
)

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")
draft_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("draft_id", default="")

# Сумісність зі старими імпортами
_request_id_var = request_id_var
_draft_id_var = draft_id_var


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


def bind_context(request_id: str | None = None, draft_id: str | None = None):
    tokens = []
    if request_id is not None:
        tokens.append(("req", request_id_var.set(request_id)))
    if draft_id is not None:
        tokens.append(("draft", draft_id_var.set(draft_id)))
    return tokens


def reset_context(tokens) -> None:
    for kind, tok in reversed(tokens):
        if kind == "req":
            request_id_var.reset(tok)
        elif kind == "draft":
            draft_id_var.reset(tok)


def current_request_id() -> str:
    return request_id_var.get()


def current_draft_id() -> str:
    return draft_id_var.get()


def _sanitize_extra(data: dict[str, Any] | None, *, skip_existing: set[str] | None = None) -> dict[str, Any]:
    if not data:
        return {}
    existing = skip_existing or set()
    cleaned: dict[str, Any] = {}
    for k, v in data.items():
        kl = k.lower()
        if kl in _FORBIDDEN_FIELDS or k in existing:
            continue
        cleaned[k] = v
    return cleaned


@dataclass(slots=True)
class ProviderCallEvent:
    ts: str
    event: str
    request_id: str
    draft_id: str
    client: str
    provider: str
    model: str
    prompt_version: str
    attempt: int
    ttfb_ms: float | None
    duration_ms: float
    status: str  # "ok" | "error" | "cache_hit" | "budget_blocked"
    error_kind: str | None  # "timeout" | "rate_limit" | "budget" | "provider_5xx" | None
    fallback_used: bool
    cache_hit: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cost_estimated: bool
    cache_key_hash: str | None = None


class JsonlTelemetry:
    """Потокобезпечний JSONL-журнал без секретів, тексту звернення та фактів."""

    def __init__(self, log_path: Path) -> None:
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def emit_provider_call(
        self,
        *,
        client: str,
        provider: str,
        model: str,
        prompt_version: str,
        attempt: int,
        ttfb_ms: float | None,
        duration_ms: float,
        status: str,
        error_kind: str | None,
        fallback_used: bool,
        cache_hit: bool,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        cost_estimated: bool,
        cache_key_hash: str | None = None,
        request_id: str | None = None,
        draft_id: str | None = None,
        extra_safe: dict[str, Any] | None = None,
    ) -> None:
        record = asdict(
            ProviderCallEvent(
                ts=datetime.now(timezone.utc).isoformat(),
                event="provider_call",
                request_id=request_id or current_request_id(),
                draft_id=draft_id or current_draft_id(),
                client=client,
                provider=provider,
                model=model,
                prompt_version=prompt_version,
                attempt=attempt,
                ttfb_ms=round(ttfb_ms, 2) if ttfb_ms is not None else None,
                duration_ms=round(duration_ms, 2),
                status=status,
                error_kind=error_kind,
                fallback_used=fallback_used,
                cache_hit=cache_hit,
                input_tokens=max(0, int(input_tokens)),
                output_tokens=max(0, int(output_tokens)),
                cost_usd=round(max(0.0, float(cost_usd)), 8),
                cost_estimated=bool(cost_estimated),
                cache_key_hash=cache_key_hash,
            )
        )
        record.update(_sanitize_extra(extra_safe, skip_existing=set(record.keys())))
        self.write_record(record)


class _JsonlLogHandler(logging.Handler):
    def __init__(self, sink: JsonlTelemetry) -> None:
        super().__init__()
        self._sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _STD_LOG_ATTRS and not k.startswith("_")
        }
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "request_id": extras.pop("request_id", None) or current_request_id(),
            "draft_id": extras.pop("draft_id", None) or current_draft_id(),
        }
        # Узгоджуємо назву поля вартості з eval/analyze.py
        if "cost" in extras and "cost_usd" not in extras:
            extras["cost_usd"] = extras.pop("cost")
        payload.update(_sanitize_extra(extras, skip_existing=set(payload.keys())))
        self._sink.write_record(payload)


_telemetry: JsonlTelemetry | None = None
_setup_lock = threading.Lock()


def setup(log_path: Path | str | None = None) -> JsonlTelemetry:
    global _telemetry
    with _setup_lock:
        if _telemetry is None:
            raw_path = log_path or os.getenv("LOG_FILE") or _DEFAULT_LOG_FILE
            resolved = Path(raw_path)
            if not resolved.is_absolute():
                resolved = Path(__file__).resolve().parent.parent / resolved
            _telemetry = JsonlTelemetry(resolved)

            root = logging.getLogger()
            root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
            already_attached = any(
                isinstance(h, _JsonlLogHandler) and h._sink._path == resolved
                for h in root.handlers
            )
            if not already_attached:
                handler = _JsonlLogHandler(_telemetry)
                handler.setLevel(logging.INFO)
                root.addHandler(handler)
    return _telemetry


def settings() -> dict[str, str]:
    sink = _telemetry or setup()
    return {"log_file": str(sink._path)}


def emit_provider_call(**kwargs: Any) -> None:
    sink = _telemetry or setup()
    sink.emit_provider_call(**kwargs)