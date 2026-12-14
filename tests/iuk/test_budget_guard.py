"""Offline tests for the SQLite budget ledger kill-switch."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from src.iuk.budget_guard import (
    BudgetExceededError,
    BudgetGuard,
    BudgetWarning,
)


def test_kill_switch_blocks_at_hard_cap(tmp_path: Path) -> None:
    db = tmp_path / "spend.sqlite"
    with BudgetGuard(db, monthly_cap_usd=10.0, kill_pct=0.9) as guard:
        guard.record_spend(
            run_id="r1",
            provider="openrouter",
            model_id="mock/model",
            prompt_tokens=100,
            cached_tokens=40,
            completion_tokens=50,
            usd_cost=9.5,
        )
        # Still under hard ceiling — allowed with warning path.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            status = guard.check_before_request(estimated_usd=0.0)
            assert status["allowed"] is True
            assert status["warning"] is True
            assert any(issubclass(w.category, BudgetWarning) for w in caught)

        guard.record_spend(
            run_id="r1",
            provider="openrouter",
            model_id="mock/model",
            usd_cost=0.5,
        )
        assert guard.total_spend_usd() == pytest.approx(10.0)

        with pytest.raises(BudgetExceededError, match="kill-switch"):
            guard.check_before_request(estimated_usd=0.01)

        # Exact ceiling already spent also blocks the next request.
        with pytest.raises(BudgetExceededError):
            guard.check_before_request(estimated_usd=0.0)


def test_projected_spend_blocks_before_request(tmp_path: Path) -> None:
    db = tmp_path / "spend.sqlite"
    with BudgetGuard(db, monthly_cap_usd=5.0) as guard:
        guard.record_spend(
            run_id="r2",
            provider="openrouter",
            model_id="mock/model",
            usd_cost=4.0,
        )
        with pytest.raises(BudgetExceededError):
            guard.check_before_request(estimated_usd=1.5)


def test_ledger_persists_columns(tmp_path: Path) -> None:
    db = tmp_path / "spend.sqlite"
    with BudgetGuard(db) as guard:
        guard.record_spend(
            run_id="persist",
            provider="openrouter",
            model_id="acctest/model",
            prompt_tokens=11,
            cached_tokens=3,
            completion_tokens=7,
            usd_cost=0.12,
            timestamp_utc="2026-12-13T00:00:00+00:00",
        )
        rows = guard.list_records("persist")
        assert len(rows) == 1
        row = rows[0]
        assert row.timestamp_utc == "2026-12-13T00:00:00+00:00"
        assert row.provider == "openrouter"
        assert row.model_id == "acctest/model"
        assert row.prompt_tokens == 11
        assert row.cached_tokens == 3
        assert row.completion_tokens == 7
        assert row.usd_cost == pytest.approx(0.12)
