"""Offline tests for SOP v2.0 runner (zero live API)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.iuk.budget_guard import BudgetExceededError, BudgetGuard
from src.iuk.runner_v17 import (
    TRUNCATED_RUNNER_ERROR,
    RunnerConfig,
    RunnerV17,
    build_openrouter_payload,
    offline_echo_transport,
    resolve_max_tokens,
)


def _guard(tmp_path: Path, cap: float = 45.0) -> BudgetGuard:
    return BudgetGuard(tmp_path / "budget.sqlite", monthly_cap_usd=cap)


def test_finish_reason_length_tagged_truncated(tmp_path: Path) -> None:
    transport = offline_echo_transport(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "partial answer cut off"},
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 4096,
                "cached_tokens": 80,
                "usd_cost": 0.0,
            },
        }
    )
    with _guard(tmp_path) as budget:
        runner = RunnerV17(budget=budget, transport=transport)
        result = runner.complete(
            RunnerConfig(model_id="mock/model", run_id="trunc-1"),
            user_content="Explain NAMUR NE43 fault bands.",
            usage_usd_cost=0.0,
        )

    assert result["truncated"] is True
    assert result["error"] == TRUNCATED_RUNNER_ERROR
    assert result["exclude_from_knowledge_zero_collapse"] is True
    assert result["finish_reason"] == "length"


def test_payload_enforces_sop_caching_and_tokens() -> None:
    cfg = RunnerConfig(
        model_id="openai/gpt-4o",
        inference_regime="extended_reasoning",
        is_reasoning_model=True,
    )
    payload = build_openrouter_payload(
        cfg,
        [{"role": "user", "content": "q"}],
    )
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] >= 8192
    assert payload["provider"]["allow_fallbacks"] is False
    assert payload["provider"]["order"]


def test_non_reasoning_min_tokens() -> None:
    assert resolve_max_tokens(max_tokens=None, is_reasoning_model=False) == 4096
    with pytest.raises(ValueError):
        resolve_max_tokens(max_tokens=2048, is_reasoning_model=False)


def test_budget_blocks_before_transport(tmp_path: Path) -> None:
    called = {"n": 0}

    def transport(_payload):
        called["n"] += 1
        return {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}

    with _guard(tmp_path, cap=1.0) as budget:
        budget.record_spend(
            run_id="pre",
            provider="openrouter",
            model_id="x",
            usd_cost=1.0,
        )
        runner = RunnerV17(budget=budget, transport=transport)
        with pytest.raises(BudgetExceededError):
            runner.complete(
                RunnerConfig(model_id="x", run_id="blocked"),
                user_content="q",
                estimated_usd=0.0,
            )
    assert called["n"] == 0


def test_inference_regimes_and_reasoning_token_log(tmp_path: Path) -> None:
    transport = offline_echo_transport(
        {
            "choices": [
                {"finish_reason": "stop", "message": {"content": "ok"}}
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "cached_tokens": 5,
                "reasoning_tokens": 12,
                "usd_cost": 0.0,
            },
        }
    )
    with _guard(tmp_path) as budget:
        runner = RunnerV17(budget=budget, transport=transport)
        out = runner.complete(
            RunnerConfig(
                model_id="mock/reasoner",
                inference_regime="extended_reasoning",
                is_reasoning_model=True,
                run_id="r-reason",
            ),
            user_content="reason about SIS voting",
            usage_usd_cost=0.0,
        )
    assert out["inference_regime"] == "extended_reasoning"
    assert out["reasoning_tokens"] == 12
