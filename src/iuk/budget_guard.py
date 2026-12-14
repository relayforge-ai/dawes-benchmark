"""Hard SQLite budget ledger and kill-switch for IUK evaluation runs.

Tracks every billed API call locally and aborts *before* issuing the next
request once the configured monthly USD ceiling is reached. Default policy:
``monthly_cap_usd=45.00``, warn at ``kill_pct=0.90``, hard abort at ``1.00``.
"""

from __future__ import annotations

import sqlite3
import threading
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional


DEFAULT_MONTHLY_CAP_USD = 45.00
DEFAULT_KILL_PCT = 0.90
DEFAULT_HARD_ABORT_PCT = 1.00

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_spend (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    run_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    usd_cost REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_api_spend_run_id ON api_spend(run_id);
CREATE INDEX IF NOT EXISTS idx_api_spend_ts ON api_spend(timestamp_utc);
"""


# One lock per ledger file so every BudgetGuard in this process, not just
# one runner, serializes check → call → record. Other processes take the
# SQLite reserved lock inside ``billing_lock``.
_LEDGER_LOCKS: dict[str, threading.RLock] = {}
_LEDGER_LOCKS_GUARD = threading.Lock()


def _ledger_lock(db_path: Path) -> threading.RLock:
    key = str(db_path)
    with _LEDGER_LOCKS_GUARD:
        lock = _LEDGER_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LEDGER_LOCKS[key] = lock
        return lock


class BudgetExceededError(RuntimeError):
    """Raised when a request would breach the hard monthly USD ceiling."""


class BudgetWarning(UserWarning):
    """Emitted when spend crosses the soft kill_pct warning threshold."""


@dataclass(frozen=True)
class SpendRecord:
    timestamp_utc: str
    run_id: str
    provider: str
    model_id: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    usd_cost: float


class BudgetGuard:
    """Local SQLite spend ledger with pre-request kill-switch."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        monthly_cap_usd: float = DEFAULT_MONTHLY_CAP_USD,
        kill_pct: float = DEFAULT_KILL_PCT,
        hard_abort_pct: float = DEFAULT_HARD_ABORT_PCT,
    ) -> None:
        if monthly_cap_usd <= 0:
            raise ValueError("monthly_cap_usd must be positive")
        if not (0.0 < kill_pct <= hard_abort_pct):
            raise ValueError("kill_pct must be in (0, hard_abort_pct]")
        if hard_abort_pct < 1.0:
            raise ValueError("hard_abort_pct must be >= 1.0 of monthly_cap")

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = self.db_path.resolve()
        self.monthly_cap_usd = float(monthly_cap_usd)
        self.kill_pct = float(kill_pct)
        self.hard_abort_pct = float(hard_abort_pct)
        self._lock = _ledger_lock(self.db_path)
        self._warned = False
        # isolation_level=None is autocommit until billing_lock issues BEGIN.
        # timeout is how long a second connection waits out an in-flight call.
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
            timeout=120,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)

    @contextmanager
    def billing_lock(self) -> Iterator[None]:
        """Hold the ledger across a pre-check, the provider call, and the write.

        A check that commits before the write lets every concurrent caller
        pass against the same total. The write transaction stays open for the
        whole call so the next caller, in this process or another, observes
        this one before its own check.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    @property
    def warning_threshold_usd(self) -> float:
        return self.monthly_cap_usd * self.kill_pct

    @property
    def hard_ceiling_usd(self) -> float:
        return self.monthly_cap_usd * self.hard_abort_pct

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "BudgetGuard":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def total_spend_usd(self) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(usd_cost), 0.0) AS total FROM api_spend"
            ).fetchone()
        return float(row["total"])

    def remaining_usd(self) -> float:
        return max(0.0, self.hard_ceiling_usd - self.total_spend_usd())

    def check_before_request(
        self,
        *,
        estimated_usd: float = 0.0,
        raise_warning: bool = True,
    ) -> dict[str, Any]:
        """Enforce soft warning and hard abort *before* the next API call.

        Hard abort triggers when current spend already meets/exceeds the
        ceiling, or when ``current + estimated_usd`` would exceed it.
        """
        if estimated_usd < 0:
            raise ValueError("estimated_usd must be non-negative")

        spent = self.total_spend_usd()
        projected = spent + float(estimated_usd)
        status: dict[str, Any] = {
            "spent_usd": spent,
            "projected_usd": projected,
            "warning_threshold_usd": self.warning_threshold_usd,
            "hard_ceiling_usd": self.hard_ceiling_usd,
            "allowed": True,
            "warning": False,
        }

        if projected >= self.hard_ceiling_usd or spent >= self.hard_ceiling_usd:
            status["allowed"] = False
            raise BudgetExceededError(
                f"Budget kill-switch: spend ${spent:.4f} "
                f"(projected ${projected:.4f}) meets/exceeds hard ceiling "
                f"${self.hard_ceiling_usd:.4f} "
                f"(cap=${self.monthly_cap_usd:.2f}). Request blocked."
            )

        if spent >= self.warning_threshold_usd or projected >= self.warning_threshold_usd:
            status["warning"] = True
            if raise_warning and not self._warned:
                self._warned = True
                warnings.warn(
                    f"Budget warning: spend ${spent:.4f} crossed "
                    f"{self.kill_pct:.0%} of ${self.monthly_cap_usd:.2f} cap "
                    f"(threshold ${self.warning_threshold_usd:.4f}).",
                    BudgetWarning,
                    stacklevel=2,
                )
        return status

    def record_spend(
        self,
        *,
        run_id: str,
        provider: str,
        model_id: str,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        usd_cost: float,
        timestamp_utc: Optional[str] = None,
    ) -> SpendRecord:
        """Append one billed API call to the ledger."""
        if usd_cost < 0:
            raise ValueError("usd_cost must be non-negative")
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
        record = SpendRecord(
            timestamp_utc=ts,
            run_id=run_id,
            provider=provider,
            model_id=model_id,
            prompt_tokens=int(prompt_tokens),
            cached_tokens=int(cached_tokens),
            completion_tokens=int(completion_tokens),
            usd_cost=float(usd_cost),
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO api_spend (
                    timestamp_utc, run_id, provider, model_id,
                    prompt_tokens, cached_tokens, completion_tokens, usd_cost
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.timestamp_utc,
                    record.run_id,
                    record.provider,
                    record.model_id,
                    record.prompt_tokens,
                    record.cached_tokens,
                    record.completion_tokens,
                    record.usd_cost,
                ),
            )
        return record

    def list_records(self, run_id: Optional[str] = None) -> list[SpendRecord]:
        with self._lock:
            if run_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM api_spend ORDER BY id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM api_spend WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
        return [
            SpendRecord(
                timestamp_utc=r["timestamp_utc"],
                run_id=r["run_id"],
                provider=r["provider"],
                model_id=r["model_id"],
                prompt_tokens=r["prompt_tokens"],
                cached_tokens=r["cached_tokens"],
                completion_tokens=r["completion_tokens"],
                usd_cost=r["usd_cost"],
            )
            for r in rows
        ]

    def snapshot(self) -> Mapping[str, float]:
        spent = self.total_spend_usd()
        return {
            "spent_usd": spent,
            "remaining_usd": max(0.0, self.hard_ceiling_usd - spent),
            "monthly_cap_usd": self.monthly_cap_usd,
            "warning_threshold_usd": self.warning_threshold_usd,
            "hard_ceiling_usd": self.hard_ceiling_usd,
        }
