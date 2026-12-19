import logging
import os
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from . import budget, cache, costs, telemetry
from .providers import mock as mock_provider
from .providers import openai_compat
from .providers.base import Provider, ProviderError, Request, Result

load_dotenv()

log = logging.getLogger("app.gateway")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))

MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

_CONCURRENCY_SEM = threading.BoundedSemaphore(max(1, MAX_CONCURRENT))
_RETRYABLE_KINDS = {"timeout", "rate_limit", "provider_5xx", "network", "transient"}


def settings() -> dict:
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    if name == "mock":
        return mock_provider.MockProvider()
    if name == "openai":
        return openai_compat.OpenAICompatProvider(model=MODEL)
    return openai_compat.OpenAICompatProvider(model=name)


def _sleep_with_cancel(seconds: float, is_cancelled: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        if is_cancelled():
            return False
        rem = deadline - time.monotonic()
        if rem <= 0:
            return True
        time.sleep(min(0.05, rem))


def _record_cost_and_budget(
    *,
    provider_name: str,
    model_name: str,
    usage: dict | None,
    text: str,
) -> tuple[float, bool, dict]:
    usage_norm = usage or {}
    cost_val, estimated = costs.estimate(
        usage_norm,
        provider=provider_name,
        model=model_name,
        output_text=text,
    )
    if cost_val > 0:
        budget.record(cost_val)
    return cost_val, estimated, usage_norm


def _run_single_attempt(
    *,
    provider_name: str,
    provider: Provider,
    request: Request,
    attempt: int,
    queue_wait_ms: float,
    on_delta: Callable[[str], None],
    is_cancelled: Callable[[], bool],
    meta: dict,
) -> tuple[Result, float | None]:
    started = time.monotonic()
    first_chunk_at: float | None = None
    last_chunk_at = started
    chunks: list[str] = []
    usage: dict | None = None
    model_used = getattr(provider, "model", None) or MODEL or ""

    log.info(
        "llm.attempt.start",
        extra={
            "request_id": meta.get("request_id"),
            "draft_id": meta.get("draft_id"),
            "client": meta.get("client"),
            "prompt_version": meta.get("prompt_version"),
            "provider": provider_name,
            "model": model_used,
            "attempt": attempt,
            "queue_wait_ms": round(queue_wait_ms, 1),
        },
    )

    try:
        for item in provider.stream(request, timeout=TIMEOUT):
            now = time.monotonic()
            if is_cancelled():
                raise ProviderError(kind="cancelled", message="Запит скасовано.", retryable=False)
            if now - started > TIMEOUT:
                raise ProviderError(kind="timeout", message="Перевищено таймаут спроби.", retryable=True)
            if now - last_chunk_at > IDLE_TIMEOUT:
                raise ProviderError(kind="timeout", message="Перевищено таймаут простою потоку.", retryable=True)

            if isinstance(item, dict):
                if item.get("usage"):
                    usage = item["usage"]
                if item.get("model"):
                    model_used = item["model"]
                delta = item.get("delta") or ""
            else:
                delta = str(item)

            if delta:
                if first_chunk_at is None:
                    first_chunk_at = now
                last_chunk_at = now
                chunks.append(delta)
                on_delta(delta)

    except ProviderError as exc:
        text_so_far = "".join(chunks)
        dur_ms = (time.monotonic() - started) * 1000
        # Якщо токени вже могли бути витрачені (були фрагменти або usage), фіксуємо вартість і бюджет
        cost_val, est, usage_norm = _record_cost_and_budget(
            provider_name=provider_name,
            model_name=model_used,
            usage=usage,
            text=text_so_far if chunks else "",
        )
        log.error(
            "llm.attempt.end",
            extra={
                "request_id": meta.get("request_id"),
                "draft_id": meta.get("draft_id"),
                "client": meta.get("client"),
                "prompt_version": meta.get("prompt_version"),
                "provider": provider_name,
                "model": model_used,
                "attempt": attempt,
                "status": "error",
                "error_kind": exc.kind,
                "ttfb_ms": round((first_chunk_at - started) * 1000, 1) if first_chunk_at else None,
                "duration_ms": round(dur_ms, 1),
                "input_tokens": usage_norm.get("input_tokens", 0),
                "output_tokens": usage_norm.get("output_tokens", 0),
                "cost": cost_val,
                "cost_estimated": est,
                "cache_hit": False,
            },
        )
        raise

    text = "".join(chunks)
    dur_ms = (time.monotonic() - started) * 1000
    cost_val, est, usage_norm = _record_cost_and_budget(
        provider_name=provider_name,
        model_name=model_used,
        usage=usage,
        text=text,
    )
    ttfb_ms = (first_chunk_at - started) * 1000 if first_chunk_at is not None else None

    log.info(
        "llm.attempt.end",
        extra={
            "request_id": meta.get("request_id"),
            "draft_id": meta.get("draft_id"),
            "client": meta.get("client"),
            "prompt_version": meta.get("prompt_version"),
            "provider": provider_name,
            "model": model_used,
            "attempt": attempt,
            "status": "ok",
            "error_kind": None,
            "ttfb_ms": round(ttfb_ms, 1) if ttfb_ms is not None else None,
            "duration_ms": round(dur_ms, 1),
            "input_tokens": usage_norm.get("input_tokens", 0),
            "output_tokens": usage_norm.get("output_tokens", 0),
            "cost": cost_val,
            "cost_estimated": est,
            "cache_hit": False,
        },
    )

    result = Result(
        text=text,
        model=model_used,
        usage=usage_norm,
        cost=cost_val,
        cost_estimated=est,
        cached=False,
    )
    return result, ttfb_ms


def generate(
    request: Request,
    on_delta: Callable[[str], None],
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
) -> Result:
    meta = dict(request.metadata or {})
    meta.setdefault("request_id", telemetry.request_id_var.get())
    fresh = bool(meta.get("fresh", False))
    cache_key = cache.make_key(request)

    if not fresh:
        hit, cached_result = cache.get(cache_key)
        if hit and cached_result is not None:
            on_status({"cache_hit": True, "provider": getattr(cached_result, "provider", PROVIDER)})
            if getattr(cached_result, "text", ""):
                on_delta(cached_result.text)
            log.info(
                "llm.summary",
                extra={
                    "request_id": meta.get("request_id"),
                    "draft_id": meta.get("draft_id"),
                    "client": meta.get("client"),
                    "prompt_version": meta.get("prompt_version"),
                    "provider": getattr(cached_result, "provider", PROVIDER),
                    "model": getattr(cached_result, "model", MODEL or ""),
                    "attempts": 0,
                    "ttfb_ms": 0.0,
                    "duration_ms": 0.0,
                    "status": "cache_hit",
                    "fallback_used": False,
                    "cost": 0.0,
                    "cost_estimated": False,
                    "cache_hit": True,
                },
            )
            return Result(
                text=cached_result.text,
                model=cached_result.model,
                usage=getattr(cached_result, "usage", {}),
                cost=0.0,
                cost_estimated=False,
                cached=True,
            )

    started_total = time.monotonic()
    deadline_total = started_total + TOTAL_TIMEOUT
    targets: list[tuple[str, bool]] = [(PROVIDER, False)]
    if FALLBACK and FALLBACK.lower() != "none" and FALLBACK != PROVIDER:
        targets.append((FALLBACK, True))

    last_error: ProviderError | None = None
    total_attempts = 0
    last_ttfb_ms: float | None = None

    for provider_name, is_fallback in targets:
        provider = make_provider(provider_name)
        if is_fallback:
            on_status({"fallback": True, "provider": provider_name})

        for attempt in range(1, MAX_ATTEMPTS + 1):
            if is_cancelled():
                raise ProviderError(kind="cancelled", message="Запит скасовано.", retryable=False)
            if time.monotonic() >= deadline_total:
                last_error = ProviderError(
                    kind="timeout",
                    message="Вичерпано загальний час очікування відповіді.",
                    retryable=False,
                )
                break

            try:
                budget.check()
            except budget.BudgetExceeded as exc:
                err = ProviderError(
                    kind="budget",
                    message=f"Денний бюджет вичерпано. Відновлення: {getattr(exc, 'reset_at', 'наступної доби')}.",
                    retryable=False,
                )
                log.error(
                    "llm.summary",
                    extra={
                        "request_id": meta.get("request_id"),
                        "draft_id": meta.get("draft_id"),
                        "client": meta.get("client"),
                        "prompt_version": meta.get("prompt_version"),
                        "provider": provider_name,
                        "model": getattr(provider, "model", MODEL or ""),
                        "attempts": total_attempts,
                        "ttfb_ms": last_ttfb_ms,
                        "duration_ms": round((time.monotonic() - started_total) * 1000, 1),
                        "status": "budget",
                        "fallback_used": is_fallback,
                        "cache_hit": False,
                    },
                )
                raise err from exc

            total_attempts += 1
            on_status({"attempt": attempt, "provider": provider_name, "fallback": is_fallback})

            q_start = time.monotonic()
            acquired = _CONCURRENCY_SEM.acquire(timeout=max(0.01, deadline_total - q_start))
            if not acquired:
                last_error = ProviderError(
                    kind="timeout",
                    message="Не дочекалися вільного слота провайдера.",
                    retryable=True,
                )
                break
            queue_wait_ms = (time.monotonic() - q_start) * 1000

            try:
                result, ttfb_ms = _run_single_attempt(
                    provider_name=provider_name,
                    provider=provider,
                    request=request,
                    attempt=attempt,
                    queue_wait_ms=queue_wait_ms,
                    on_delta=on_delta,
                    is_cancelled=is_cancelled,
                    meta=meta,
                )
                last_ttfb_ms = ttfb_ms
                result.fallback_used = is_fallback

                # Кешуємо лише основний провайдер і не-mock (щоб підставні відповіді не забруднювали кеш)
                if not is_fallback and provider_name != "mock":
                    cache.put(cache_key, result)

                log.info(
                    "llm.summary",
                    extra={
                        "request_id": meta.get("request_id"),
                        "draft_id": meta.get("draft_id"),
                        "client": meta.get("client"),
                        "prompt_version": meta.get("prompt_version"),
                        "provider": provider_name,
                        "model": result.model,
                        "attempts": total_attempts,
                        "ttfb_ms": ttfb_ms,
                        "duration_ms": round((time.monotonic() - started_total) * 1000, 1),
                        "status": "ok",
                        "fallback_used": is_fallback,
                        "input_tokens": (result.usage or {}).get("input_tokens", 0),
                        "output_tokens": (result.usage or {}).get("output_tokens", 0),
                        "cost": result.cost,
                        "cost_estimated": result.cost_estimated,
                        "cache_hit": False,
                    },
                )
                return result

            except ProviderError as exc:
                last_error = exc
                if exc.kind == "budget" or not exc.retryable:
                    break
                remaining_budget = deadline_total - time.monotonic()
                retry_after = float(getattr(exc, "retry_after", 0.0) or 0.0)
                if retry_after > remaining_budget:
                    break
                delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1)))
                delay = max(delay, retry_after) * (0.75 + random.random() * 0.5)
                if delay > remaining_budget:
                    break
                log.warning(
                    "llm.retry",
                    extra={
                        "request_id": meta.get("request_id"),
                        "draft_id": meta.get("draft_id"),
                        "provider": provider_name,
                        "attempt": attempt,
                        "error_kind": exc.kind,
                        "delay_s": round(delay, 2),
                    },
                )
                if not _sleep_with_cancel(delay, is_cancelled):
                    raise ProviderError(kind="cancelled", message="Запит скасовано.", retryable=False)
            finally:
                _CONCURRENCY_SEM.release()

        if is_fallback:
            log.warning(
                "llm.fallback.exhausted",
                extra={
                    "request_id": meta.get("request_id"),
                    "draft_id": meta.get("draft_id"),
                    "provider": provider_name,
                },
            )

    final_err = last_error or ProviderError(
        kind="provider_5xx",
        message="Провайдер не повернув відповідь.",
        retryable=False,
    )
    log.error(
        "llm.summary",
        extra={
            "request_id": meta.get("request_id"),
            "draft_id": meta.get("draft_id"),
            "client": meta.get("client"),
            "prompt_version": meta.get("prompt_version"),
            "provider": targets[-1][0],
            "model": MODEL or "",
            "attempts": total_attempts,
            "ttfb_ms": last_ttfb_ms,
            "duration_ms": round((time.monotonic() - started_total) * 1000, 1),
            "status": "error",
            "error_kind": final_err.kind,
            "fallback_used": len(targets) > 1,
            "cache_hit": False,
        },
    )
    raise final_err