from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _parse_ts(raw: Any) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _get_cost(r: dict[str, Any]) -> float:
    for key in ("cost_usd", "cost"):
        if key in r and r[key] is not None:
            try:
                return float(r[key])
            except (TypeError, ValueError):
                pass
    return 0.0


def _get_cache_hit(r: dict[str, Any]) -> bool:
    for key in ("cache_hit", "cached"):
        if key in r and r[key] is not None:
            return bool(r[key])
    return r.get("status") == "cache_hit"


def _get_error_kind(r: dict[str, Any]) -> str | None:
    for key in ("error_kind", "error"):
        val = r.get(key)
        if val:
            return str(val)
    return None


def _get_cache_key(r: dict[str, Any]) -> str | None:
    for key in ("cache_key_hash", "cache_key"):
        val = r.get(key)
        if val:
            return str(val)
    return None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = int((len(s) - 1) * p)
    return round(s[idx], 2)


def load_records(log_file: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in log_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def filter_records(
    records: list[dict[str, Any]],
    *,
    date_str: str | None = None,
    days: int | None = None,
) -> list[dict[str, Any]]:
    if not date_str and days is None:
        return records

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days) if days is not None else None
    out: list[dict[str, Any]] = []

    for r in records:
        dt = _parse_ts(r.get("ts"))
        if date_str:
            day_part = dt.strftime("%Y-%m-%d") if dt else str(r.get("ts", ""))[:10]
            if day_part != date_str:
                continue
        if cutoff is not None and (dt is None or dt < cutoff):
            continue
        out.append(r)
    return out


def print_draft_report(records: list[dict[str, Any]], draft_id: str) -> None:
    draft_recs = [r for r in records if r.get("draft_id") == draft_id]
    print(f"=== Чернетка {draft_id} ({len(draft_recs)} подій) ===")
    total_cost = 0.0
    for r in draft_recs:
        cost = _get_cost(r)
        total_cost += cost
        est = " (est)" if r.get("cost_estimated") else ""
        print(
            f"{r.get('ts')} req={r.get('request_id')} "
            f"event={r.get('event') or r.get('msg') or '-'} "
            f"{r.get('provider')}/{r.get('model')} attempt={r.get('attempt')} "
            f"status={r.get('status')} err={_get_error_kind(r)} "
            f"fallback={r.get('fallback_used')} cache={_get_cache_hit(r)} "
            f"ttfb={r.get('ttfb_ms')}ms dur={r.get('duration_ms')}ms "
            f"cost={cost:.6f}{est}"
        )
    print(f"Разом за чернеткою: {total_cost:.6f} USD")


def analyze(records: list[dict[str, Any]]) -> dict[str, Any]:
    # Для метрик викликів пріоритетно беремо записи з тривалістю (llm.attempt.end / llm.summary / provider_call)
    call_records = [
        r for r in records
        if r.get("event") in {"provider_call", "llm.summary", "llm.attempt.end"}
        or ("duration_ms" in r and r.get("event") != "http.request")
    ]
    if not call_records:
        call_records = records

    durations = [float(r["duration_ms"]) for r in call_records if r.get("duration_ms") is not None]
    ttfbs = [float(r["ttfb_ms"]) for r in call_records if r.get("ttfb_ms") is not None]
    queue_waits = [float(r["queue_wait_ms"]) for r in call_records if r.get("queue_wait_ms") is not None]

    slowest = sorted(
        call_records,
        key=lambda r: float(r.get("duration_ms") or 0.0),
        reverse=True,
    )[:10]

    failures = Counter(
        _get_error_kind(r) or "unknown"
        for r in call_records
        if r.get("status") == "error" or _get_error_kind(r) is not None
    )

    # «Що ми оплатили двічі»: платні успішні виклики (не з кешу)
    paid_ok_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    paid_ok_by_draft: dict[str, list[dict[str, Any]]] = defaultdict(list)

    spend_by_day_model: dict[tuple[str, str, str], float] = defaultdict(float)
    estimated_calls = 0
    total_cost = 0.0
    estimated_cost = 0.0

    cache_eligible = 0
    cache_hits = 0

    for r in call_records:
        status = r.get("status")
        hit = _get_cache_hit(r)
        cost = _get_cost(r)
        est = bool(r.get("cost_estimated"))

        if status in {"ok", "cache_hit"}:
            cache_eligible += 1
            if hit:
                cache_hits += 1

        dt = _parse_ts(r.get("ts"))
        day = dt.strftime("%Y-%m-%d") if dt else str(r.get("ts", ""))[:10]
        provider = str(r.get("provider") or "unknown")
        model = str(r.get("model") or "unknown")
        spend_by_day_model[(day, provider, model)] += cost
        total_cost += cost
        if est:
            estimated_calls += 1
            estimated_cost += cost

        if status == "ok" and not hit and cost > 0:
            ck = _get_cache_key(r)
            if ck:
                paid_ok_by_key[ck].append(r)
            did = r.get("draft_id")
            if did:
                paid_ok_by_draft[str(did)].append(r)

    dup_keys = {k: len(v) for k, v in paid_ok_by_key.items() if len(v) > 1}
    dup_drafts = {d: len(v) for d, v in paid_ok_by_draft.items() if len(v) > 1}

    return {
        "records_total": len(records),
        "call_records": len(call_records),
        "duration_ms": {
            "p50": percentile(durations, 0.50),
            "p95": percentile(durations, 0.95),
            "p99": percentile(durations, 0.99),
        },
        "ttfb_ms": {
            "p50": percentile(ttfbs, 0.50),
            "p95": percentile(ttfbs, 0.95),
            "p99": percentile(ttfbs, 0.99),
        },
        "queue_wait_ms": {
            "p50": percentile(queue_waits, 0.50),
            "p95": percentile(queue_waits, 0.95),
        },
        "slowest": [
            {
                "request_id": r.get("request_id"),
                "draft_id": r.get("draft_id"),
                "provider": r.get("provider"),
                "model": r.get("model"),
                "ttfb_ms": r.get("ttfb_ms"),
                "duration_ms": r.get("duration_ms"),
                "status": r.get("status"),
            }
            for r in slowest
        ],
        "failures_by_kind": dict(failures),
        "double_paid": {
            "keys_count": len(dup_keys),
            "drafts_count": len(dup_drafts),
            "duplicate_keys": dup_keys,
            "duplicate_drafts": dup_drafts,
        },
        "cost_usd": {
            "total": round(total_cost, 6),
            "estimated_total": round(estimated_cost, 6),
            "estimated_calls": estimated_calls,
            "by_day_model": {
                f"{d} {p}/{m}": round(v, 6)
                for (d, p, m), v in sorted(spend_by_day_model.items())
            },
        },
        "cache": {
            "hits": cache_hits,
            "eligible": cache_eligible,
            "hit_rate_pct": round((cache_hits / cache_eligible * 100.0), 1) if cache_eligible else 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Аналіз JSONL-журналу ПР11")
    parser.add_argument("log_file", type=Path)
    parser.add_argument("--draft-id", default=None, help="Показати хронологію конкретної чернетки")
    parser.add_argument("--date", default=None, help="Фільтр за датою UTC (YYYY-MM-DD)")
    parser.add_argument("--days", type=int, default=None, help="Вікно останніх N днів (наприклад, 7)")
    parser.add_argument("--json", action="store_true", help="Вивести звіт у JSON")
    args = parser.parse_args()

    records = load_records(args.log_file)
    filtered = filter_records(records, date_str=args.date, days=args.days)

    if args.draft_id:
        print_draft_report(records, args.draft_id)
        return

    report = analyze(filtered)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    d = report["duration_ms"]
    t = report["ttfb_ms"]
    q = report["queue_wait_ms"]
    c = report["cost_usd"]
    dp = report["double_paid"]
    ch = report["cache"]

    print(f"Записів: {report['records_total']} (викликів: {report['call_records']})")
    print(f"Тривалість (ms): p50={d['p50']} p95={d['p95']} p99={d['p99']}")
    print(f"TTFB (ms):       p50={t['p50']} p95={t['p95']} p99={t['p99']}")
    print(f"Черга (ms):      p50={q['p50']} p95={q['p95']}")
    print("Найповільніші виклики:")
    for item in report["slowest"]:
        print(
            f"  req={item['request_id']} draft={item['draft_id']} "
            f"{item['provider']}/{item['model']} ttfb={item['ttfb_ms']}ms "
            f"dur={item['duration_ms']}ms status={item['status']}"
        )
    print("Невдалі за видом:", report["failures_by_kind"])