from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

_DEFAULT_STATE_FILE = Path(__file__).resolve().parent.parent / "logs" / "budget_state.json"
_DEFAULT_LIMIT_USD = float(os.getenv("DAILY_BUDGET_USD", "5.0"))
_DEFAULT_WARNING_RATIO = float(os.getenv("BUDGET_WARNING_RATIO", "0.8"))


class BudgetExceededError(Exception):
    error_kind = "budget"

    def __init__(
        self,
        reset_at_iso: str,
        spent_usd: float,
        limit_usd: float,
        message: str | None = None,
    ) -> None:
        self.reset_at = reset_at_iso
        self.reset_at_iso = reset_at_iso
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        now_utc = datetime.now(timezone.utc)
        try:
            reset_dt = datetime.fromisoformat(reset_at_iso)
            if reset_dt.tzinfo is None:
                reset_dt = reset_dt.replace(tzinfo=timezone.utc)
            self.retry_after_seconds = max(1, int((reset_dt - now_utc).total_seconds()))
        except ValueError:
            self.retry_after_seconds = 60
        super().__init__(
            message
            or f"Денний бюджет вичерпано ({spent_usd:.6f}/{limit_usd:.6f} USD). Відновлення: {reset_at_iso}."
        )


BudgetExceeded = BudgetExceededError


@dataclass(slots=True)
class BudgetSnapshot:
    day_utc: str
    spent_usd: float
    limit_usd: float
    remaining_usd: float
    warning: bool
    reset_at_iso: str


class DailyBudget:
    def __init__(
        self,
        state_path: Path,
        daily_limit_usd: float,
        warning_ratio: float = 0.8,
    ) -> None:
        self._path = Path(state_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self.daily_limit_usd = float(daily_limit_usd)
        self.warning_ratio = float(warning_ratio)
        self._lock = threading.Lock()
        self._state = self._load()

    @staticmethod
    def _current_day_and_reset(now: datetime) -> tuple[str, str]:
        now_utc = now.astimezone(timezone.utc)
        day_str = now_utc.strftime("%Y-%m-%d")
        next_midnight = (now_utc + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return day_str, next_midnight.isoformat()

    def _load(self) -> dict:
        now = datetime.now(timezone.utc)
        day_str, _ = self._current_day_and_reset(now)
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                if data.get("day_utc") == day_str:
                    return {"day_utc": day_str, "spent_usd": float(data.get("spent_usd", 0.0))}
            except Exception:
                pass
        return {"day_utc": day_str, "spent_usd": 0.0}

    def _save_atomic(self) -> None:
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)

    def _rollover_if_needed(self, now: datetime) -> tuple[str, str]:
        day_str, reset_iso = self._current_day_and_reset(now)
        if self._state.get("day_utc") != day_str:
            self._state = {"day_utc": day_str, "spent_usd": 0.0}
            self._save_atomic()
        return day_str, reset_iso

    def check_before_call(self, estimated_min_cost_usd: float = 0.0) -> BudgetSnapshot:
        now = datetime.now(timezone.utc)
        with self._lock:
            day_str, reset_iso = self._rollover_if_needed(now)
            spent = float(self._state["spent_usd"])
            if spent + estimated_min_cost_usd > self.daily_limit_usd:
                raise BudgetExceededError(reset_iso, spent, self.daily_limit_usd)
            remaining = max(0.0, self.daily_limit_usd - spent)
            warning = spent >= self.daily_limit_usd * self.warning_ratio
            return BudgetSnapshot(
                day_utc=day_str,
                spent_usd=round(spent, 6),
                limit_usd=self.daily_limit_usd,
                remaining_usd=round(remaining, 6),
                warning=warning,
                reset_at_iso=reset_iso,
            )

    def record_spend(self, amount_usd: float) -> BudgetSnapshot:
        now = datetime.now(timezone.utc)
        with self._lock:
            day_str, reset_iso = self._rollover_if_needed(now)
            self._state["spent_usd"] = round(
                float(self._state["spent_usd"]) + max(0.0, amount_usd), 8
            )
            self._save_atomic()
            spent = float(self._state["spent_usd"])
            remaining = max(0.0, self.daily_limit_usd - spent)
            warning = spent >= self.daily_limit_usd * self.warning_ratio
            return BudgetSnapshot(
                day_utc=day_str,
                spent_usd=round(spent, 6),
                limit_usd=self.daily_limit_usd,
                remaining_usd=round(remaining, 6),
                warning=warning,
                reset_at_iso=reset_iso,
            )

    def snapshot(self) -> BudgetSnapshot:
        now = datetime.now(timezone.utc)
        with self._lock:
            day_str, reset_iso = self._rollover_if_needed(now)
            spent = float(self._state["spent_usd"])
            return BudgetSnapshot(
                day_utc=day_str,
                spent_usd=round(spent, 6),
                limit_usd=self.daily_limit_usd,
                remaining_usd=round(max(0.0, self.daily_limit_usd - spent), 6),
                warning=spent >= self.daily_limit_usd * self.warning_ratio,
                reset_at_iso=reset_iso,
            )


_budget: DailyBudget | None = None
_budget_lock = threading.Lock()


def _get_budget() -> DailyBudget:
    global _budget
    with _budget_lock:
        if _budget is None:
            raw_path = os.getenv("BUDGET_STATE_FILE") or _DEFAULT_STATE_FILE
            resolved = Path(raw_path)
            if not resolved.is_absolute():
                resolved = Path(__file__).resolve().parent.parent / resolved
            _budget = DailyBudget(
                state_path=resolved,
                daily_limit_usd=_DEFAULT_LIMIT_USD,
                warning_ratio=_DEFAULT_WARNING_RATIO,
            )
    return _budget


def settings() -> dict:
    b = _get_budget()
    return {
        "daily_limit_usd": b.daily_limit_usd,
        "warning_ratio": b.warning_ratio,
        "state_file": str(b._path),
    }


def status() -> dict:
    snap = _get_budget().snapshot()
    return {
        "day_utc": snap.day_utc,
        "spent_usd": snap.spent_usd,
        "limit_usd": snap.limit_usd,
        "remaining_usd": snap.remaining_usd,
        "warning": snap.warning,
        "reset_at": snap.reset_at_iso,
    }


def check(estimated_min_cost_usd: float = 0.0) -> dict:
    snap = _get_budget().check_before_call(estimated_min_cost_usd)
    return {
        "day_utc": snap.day_utc,
        "spent_usd": snap.spent_usd,
        "limit_usd": snap.limit_usd,
        "remaining_usd": snap.remaining_usd,
        "warning": snap.warning,
        "reset_at": snap.reset_at_iso,
    }


def record(amount_usd: float) -> dict:
    snap = _get_budget().record_spend(amount_usd)
    return {
        "day_utc": snap.day_utc,
        "spent_usd": snap.spent_usd,
        "limit_usd": snap.limit_usd,
        "remaining_usd": snap.remaining_usd,
        "warning": snap.warning,
        "reset_at": snap.reset_at_iso,
    }