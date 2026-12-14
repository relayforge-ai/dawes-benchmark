"""Offline tests for SOP v2.0 runner (zero live API)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from src.iuk.budget_guard import BudgetExceededError, BudgetGuard
from src.iuk.runner_v17 import (
    TRUNCATED_RUNNER_ERROR,
    RunnerConfig,
    UnpricedResponseError,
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


def _stop_response(usage: dict) -> dict:
    return {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}], "usage": usage}


def test_kill_switch_uses_openrouter_usage_cost(tmp_path: Path) -> None:
    calls = {"n": 0}

    def transport(_payload):
        calls["n"] += 1
        return _stop_response({"prompt_tokens": 1000, "completion_tokens": 500, "cost": 5.0})

    with _guard(tmp_path, cap=45.0) as budget:
        runner = RunnerV17(budget=budget, transport=transport)
        with pytest.raises(BudgetExceededError):
            for _ in range(20):
                runner.complete(RunnerConfig(model_id="m", run_id="cost"), "q")
        assert budget.total_spend_usd() <= 45.0
    assert calls["n"] == 9


def test_unpriced_response_halts_run(tmp_path: Path) -> None:
    with _guard(tmp_path) as budget:
        runner = RunnerV17(budget=budget, transport=lambda _p: _stop_response({"prompt_tokens": 5}))
        with pytest.raises(UnpricedResponseError):
            runner.complete(RunnerConfig(model_id="m"), "q")
        out = runner.complete(RunnerConfig(model_id="m"), "q", estimated_usd=0.25)
        assert out["usd_cost"] == pytest.approx(0.25)


def test_concurrent_requests_cannot_overshoot_cap(tmp_path: Path) -> None:
    calls = {"n": 0}

    def transport(_payload):
        time.sleep(0.02)
        calls["n"] += 1
        return _stop_response({"cost": 4.0})

    with _guard(tmp_path, cap=10.0) as budget:
        runner = RunnerV17(budget=budget, transport=transport)

        def worker() -> None:
            try:
                runner.complete(RunnerConfig(model_id="m"), "q", estimated_usd=4.0)
            except BudgetExceededError:
                pass

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert budget.total_spend_usd() <= 10.0
    assert calls["n"] == 2


@pytest.mark.parametrize(
    "choice",
    [
        {"finish_reason": None, "native_finish_reason": "max_tokens"},
        {"finish_reason": "max_tokens"},
        {"finish_reason": "MAX_TOKENS"},
        {"finish_reason": "stop", "native_finish_reason": "max_output_tokens"},
    ],
)
def test_native_truncation_reasons_tagged(tmp_path: Path, choice: dict) -> None:
    response = {"choices": [{**choice, "message": {"content": "cut"}}], "usage": {"cost": 0.0}}
    with _guard(tmp_path) as budget:
        out = RunnerV17(budget=budget, transport=offline_echo_transport(response)).complete(
            RunnerConfig(model_id="m"), "q"
        )
    assert out["truncated"] is True
    assert out["error"] == TRUNCATED_RUNNER_ERROR
