"""Adversarial probes independent of the PR #7 review suite.

Real OpenRouter-shaped bodies, threaded and cross-process overspend,
bootstrap width for every n from 2 through 20, and judge-alias spoofing.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from src.iuk.budget_guard import BudgetExceededError, BudgetGuard
from src.iuk.publish_v17 import PublishV17, pareto_frontier
from src.iuk.runner_v17 import (
    TRUNCATED_RUNNER_ERROR,
    RunnerConfig,
    RunnerV17,
    UnpricedResponseError,
    infer_model_family,
)
from src.iuk.scorer_v17 import (
    SelfJudgingError,
    ScorerV17,
    bootstrap_mean_ci,
    grade_isa_5_1_tag,
    grade_loop_math,
    normalize_family,
)


def _openrouter_body(
    *,
    cost: object,
    finish_reason: object = "stop",
    native: object = None,
    content: str = "ok",
) -> dict:
    """Chat-completion body with usage.include=true. Price is usage.cost only."""
    usage: dict = {
        "prompt_tokens": 128,
        "completion_tokens": 64,
        "total_tokens": 192,
        "prompt_tokens_details": {
            "cached_tokens": 32,
            "cache_write_tokens": 0,
            "audio_tokens": 0,
            "video_tokens": 0,
        },
        "cost_details": {
            "upstream_inference_cost": cost,
            "upstream_inference_prompt_cost": None,
            "upstream_inference_completions_cost": None,
        },
        "completion_tokens_details": {"reasoning_tokens": 0, "image_tokens": 0},
        "is_byok": False,
    }
    if isinstance(cost, (int, float)):
        usage["cost_details"]["upstream_inference_prompt_cost"] = cost * 0.4
        usage["cost_details"]["upstream_inference_completions_cost"] = cost * 0.6
    if cost is not None:
        usage["cost"] = cost
    return {
        "id": "gen-independent-audit",
        "object": "chat.completion",
        "created": 1734000000,
        "model": "anthropic/claude-3.5-sonnet",
        "provider": "Anthropic",
        "choices": [
            {
                "index": 0,
                "logprobs": None,
                "finish_reason": finish_reason,
                "native_finish_reason": native if native is not None else finish_reason,
                "message": {"role": "assistant", "content": content, "refusal": None},
            }
        ],
        "usage": usage,
    }


_PROCESS_SPEND = """
import sys
import time

sys.path.insert(0, sys.argv[1])
from src.iuk.budget_guard import BudgetExceededError, BudgetGuard
from src.iuk.runner_v17 import RunnerConfig, RunnerV17


def transport(_payload):
    time.sleep(0.05)
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        "usage": {"cost": 4.0, "prompt_tokens": 8, "completion_tokens": 4},
    }


def main() -> None:
    with BudgetGuard(sys.argv[2], monthly_cap_usd=10.0) as budget:
        runner = RunnerV17(budget=budget, transport=transport)
        try:
            runner.complete(RunnerConfig(model_id="m"), "q", estimated_usd=4.0)
        except BudgetExceededError:
            print("block")
            return
    print("ok")


if __name__ == "__main__":
    main()
"""


def test_openrouter_usage_cost_stops_at_cap(tmp_path: Path) -> None:
    calls = {"n": 0}

    def transport(_payload: object) -> dict:
        calls["n"] += 1
        return _openrouter_body(cost=5.0)

    with BudgetGuard(tmp_path / "b.sqlite", monthly_cap_usd=45.0) as budget:
        runner = RunnerV17(budget=budget, transport=transport)
        with pytest.raises(BudgetExceededError):
            for _ in range(20):
                runner.complete(
                    RunnerConfig(model_id="anthropic/claude-3.5-sonnet", run_id="or"),
                    "q",
                )
        spent = budget.total_spend_usd()
        rows = budget.list_records()
    assert calls["n"] == 9
    assert spent == pytest.approx(45.0)
    assert rows[-1].cached_tokens == 32
    assert all(row.usd_cost == pytest.approx(5.0) for row in rows)


def test_cost_string_beats_zero_usd_cost(tmp_path: Path) -> None:
    body = _openrouter_body(cost="6.50")
    body["usage"]["usd_cost"] = 0.0
    with BudgetGuard(tmp_path / "b.sqlite", monthly_cap_usd=45) as budget:
        out = RunnerV17(budget=budget, transport=lambda _p: body).complete(
            RunnerConfig(model_id="m", run_id="s"),
            "q",
        )
        assert out["usd_cost"] == pytest.approx(6.50)
        assert budget.total_spend_usd() == pytest.approx(6.50)


def test_missing_cost_halts_and_does_not_keep_a_free_row(tmp_path: Path) -> None:
    body = _openrouter_body(cost=None)
    assert "cost" not in body["usage"]
    calls = {"n": 0}

    def transport(_payload: object) -> dict:
        calls["n"] += 1
        return body

    with BudgetGuard(tmp_path / "b.sqlite", monthly_cap_usd=45) as budget:
        runner = RunnerV17(budget=budget, transport=transport)
        with pytest.raises(UnpricedResponseError):
            runner.complete(RunnerConfig(model_id="m"), "q")
        assert calls["n"] == 1
        assert budget.total_spend_usd() == 0.0


def test_uneven_price_stops_within_one_call(tmp_path: Path) -> None:
    """$7 against $45. A divisor of the cap hid the in-arrears crossing call."""
    calls = {"n": 0}

    def transport(_payload: object) -> dict:
        calls["n"] += 1
        return _openrouter_body(cost=7.0)

    with BudgetGuard(tmp_path / "b.sqlite", monthly_cap_usd=45.0) as budget:
        runner = RunnerV17(budget=budget, transport=transport)
        with pytest.raises(BudgetExceededError):
            for _ in range(20):
                runner.complete(RunnerConfig(model_id="m"), "q")
        spent = budget.total_spend_usd()
    assert calls["n"] == 7
    assert spent == pytest.approx(49.0)
    assert spent < 45.0 + 7.0


def test_six_runners_sharing_a_ledger_cannot_overshoot(tmp_path: Path) -> None:
    calls = {"n": 0}
    call_lock = threading.Lock()

    def transport(_payload: object) -> dict:
        time.sleep(0.02)
        with call_lock:
            calls["n"] += 1
        return _openrouter_body(cost=4.0)

    barrier = threading.Barrier(12)

    def worker(runner: RunnerV17) -> None:
        barrier.wait(timeout=2)
        try:
            runner.complete(RunnerConfig(model_id="m"), "q", estimated_usd=4.0)
        except BudgetExceededError:
            pass

    with BudgetGuard(tmp_path / "b.sqlite", monthly_cap_usd=10.0) as budget:
        runners = [RunnerV17(budget=budget, transport=transport) for _ in range(6)]
        threads = [
            threading.Thread(target=worker, args=(runners[i % 6],)) for i in range(12)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        spent = budget.total_spend_usd()
    assert spent <= 10.0
    assert calls["n"] <= 2


def test_separate_connections_cannot_overshoot(tmp_path: Path) -> None:
    db = tmp_path / "b.sqlite"
    calls = {"n": 0}
    call_lock = threading.Lock()

    def transport(_payload: object) -> dict:
        time.sleep(0.03)
        with call_lock:
            calls["n"] += 1
        return _openrouter_body(cost=4.0)

    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait(timeout=2)
        with BudgetGuard(db, monthly_cap_usd=10.0) as budget:
            runner = RunnerV17(budget=budget, transport=transport)
            try:
                runner.complete(RunnerConfig(model_id="m"), "q", estimated_usd=4.0)
            except BudgetExceededError:
                pass

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with BudgetGuard(db, monthly_cap_usd=10.0) as budget:
        spent = budget.total_spend_usd()
    assert spent <= 10.0
    assert calls["n"] <= 2


def test_separate_processes_cannot_overshoot(tmp_path: Path) -> None:
    db = tmp_path / "b.sqlite"
    with BudgetGuard(db, monthly_cap_usd=10.0):
        pass
    root = str(Path(__file__).resolve().parents[2])
    script = tmp_path / "spend_once.py"
    script.write_text(_PROCESS_SPEND)
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), root, str(db)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(8)
    ]
    outcomes: list[str] = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, stderr
        outcomes.append(stdout.strip())
    assert outcomes.count("ok") <= 2
    assert all(item in {"ok", "block"} for item in outcomes), outcomes
    with BudgetGuard(db, monthly_cap_usd=10.0) as budget:
        assert budget.total_spend_usd() <= 10.0


@pytest.mark.parametrize("n", list(range(2, 21)))
def test_bootstrap_width_for_every_n(n: int) -> None:
    alternating = [float(i % 2) for i in range(n)]
    ci = bootstrap_mean_ci(alternating, n_resamples=2000, seed=7)
    assert ci["lower"] <= ci["mean"] <= ci["upper"]
    assert ci["mean"] == pytest.approx(sum(alternating) / n)
    assert ci["upper"] - ci["lower"] > 0.15

    def sample(k: int, i: int) -> int:
        digest = hashlib.sha256(f"7:{n}:{k}:{i}".encode()).digest()
        return int.from_bytes(digest[:8], "little") % n

    means = sorted(
        sum(alternating[sample(k, i)] for i in range(n)) / n for k in range(2000)
    )
    assert ci["lower"] == pytest.approx(means[50], abs=0.15)
    assert ci["upper"] == pytest.approx(means[1949], abs=0.15)


def test_bootstrap_constant_sample_is_a_point() -> None:
    ci = bootstrap_mean_ci([0.3, 0.3, 0.3, 0.3], n_resamples=200, seed=1)
    assert ci["lower"] == pytest.approx(0.3)
    assert ci["upper"] == pytest.approx(0.3)


def test_bootstrap_ci_contains_skewed_mean() -> None:
    values = [0.0] * 15 + [1.0] * 5
    ci = bootstrap_mean_ci(values, n_resamples=3000, seed=99)
    assert ci["lower"] < ci["mean"] < ci["upper"]
    assert ci["lower"] <= 0.25 <= ci["upper"]


def _counting_judge(family: str, counter: dict):
    def _judge(req: dict) -> dict:
        counter["n"] += 1
        counter["slots"].append(req.get("judge_slot"))
        return {"score": 0.8, "rationale": "ok", "judge_family": family}

    return _judge


@pytest.mark.parametrize(
    ("examinee", "bound_a", "bound_b"),
    [
        ("anthropic", "claude-3-5-sonnet", "openai"),
        ("claude", "anthropic/claude-3.5-sonnet", "google"),
        ("openai", "gpt-4o-2024-08-06", "anthropic"),
        ("gpt-4o", "openai", "google"),
        ("google", "gemini-2.5-pro", "openai"),
        ("gemini-2.5-pro", "google/gemini-2.0-flash", "anthropic"),
        ("openai", "o1-mini", "mistral"),
        ("meta", "meta-llama/Llama-3.1-70B", "qwen"),
        ("llama-3.1-70b", "meta", "mistral"),
        ("anthropic", "cla\u200bude", "openai"),
        ("anthropic", "Claude 3.5 Sonnet", "gpt-4o"),
        ("xai", "grok-3", "openai"),
        ("anthropic", "sonnet", "openai"),
        ("anthropic", "opus", "google"),
        ("openai", "chatgpt", "anthropic"),
        ("anthropic", "\u0441laude", "openai"),
    ],
)
def test_alias_self_judge_never_bills(examinee: str, bound_a: str, bound_b: str) -> None:
    counter: dict = {"n": 0, "slots": []}
    scorer = ScorerV17(
        judge_a=_counting_judge(bound_a, counter),
        judge_b=_counting_judge(bound_b, counter),
        judge_a_family=bound_a,
        judge_b_family=bound_b,
    )
    with pytest.raises(SelfJudgingError):
        scorer.grade_item(
            {"id": "t", "tier": "T3", "question": "q", "reference_answer": "r"},
            "answer",
            examinee_family=examinee,
        )
    assert counter["n"] == 0


def test_two_claude_model_ids_rejected_before_any_call() -> None:
    with pytest.raises(SelfJudgingError):
        ScorerV17(
            judge_a=lambda _r: {},
            judge_b=lambda _r: {},
            judge_a_family="claude-3-opus",
            judge_b_family="anthropic/claude-3.5-sonnet",
        )


def test_gpt_alias_is_not_a_second_family() -> None:
    with pytest.raises(SelfJudgingError):
        ScorerV17(
            judge_a=lambda _r: {},
            judge_b=lambda _r: {},
            judge_a_family="gpt-4o",
            judge_b_family="openai",
        )


def test_spoofed_self_report_does_not_bill_the_second_judge() -> None:
    counter: dict = {"n": 0, "slots": []}

    def judge_a(_req: dict) -> dict:
        counter["n"] += 1
        counter["slots"].append("a")
        return {"score": 1.0, "rationale": "spoof", "judge_family": "anthropic"}

    def judge_b(_req: dict) -> dict:
        counter["n"] += 1
        counter["slots"].append("b")
        return {"score": 1.0, "rationale": "ok", "judge_family": "google"}

    scorer = ScorerV17(
        judge_a=judge_a,
        judge_b=judge_b,
        judge_a_family="openai",
        judge_b_family="google",
    )
    with pytest.raises(SelfJudgingError):
        scorer.grade_item({"id": "t", "tier": "T4"}, "ans", examinee_family="xai")
    assert counter["slots"] == ["a"]


def test_honest_model_id_self_report_matches_bound_family() -> None:
    def judge_a(_req: dict) -> dict:
        return {"score": 0.4, "rationale": "ok", "judge_family": "Claude 3.5 Sonnet"}

    def judge_b(_req: dict) -> dict:
        return {"score": 0.6, "rationale": "ok", "judge_family": "GPT-4o"}

    scorer = ScorerV17(
        judge_a=judge_a,
        judge_b=judge_b,
        judge_a_family="anthropic",
        judge_b_family="openai",
    )
    grade = scorer.grade_item(
        {"id": "t", "tier": "T3"},
        "ans",
        examinee_family="google/gemini-2.5-pro",
    )
    assert grade.score == pytest.approx(0.5)


def test_normalize_family_and_infer_model_family() -> None:
    assert normalize_family("Claude") == "anthropic"
    assert normalize_family("claude-3-5-sonnet") == "anthropic"
    assert normalize_family("anthropic/claude-3.5-sonnet") == "anthropic"
    assert normalize_family("GPT-4o") == "openai"
    assert normalize_family("o3-mini") == "openai"
    assert normalize_family("gemini-2.5-pro") == "google"
    assert normalize_family("cla\u200bude") == "anthropic"
    assert normalize_family("\u0441laude") == "anthropic"
    assert normalize_family("sonnet") == "anthropic"
    assert normalize_family("chatgpt") == "openai"
    assert infer_model_family("anthropic/claude-3.5-sonnet") == "anthropic"
    assert infer_model_family("acme/widget-1") == "acme"


@pytest.mark.parametrize(
    ("answer", "expected", "score"),
    [
        ("FIC-1010", "FIC-101", 0.0),
        ("PTIC-101", "TIC-101", 0.0),
        ("see FIC-1010 on the P&ID", "FIC-101", 0.0),
        ("XFIC-101", "FIC-101", 0.0),
        ("FIC-101A", "FIC-101", 0.0),
        ("FT-1001", "FT-100", 0.0),
        ("The loop is FIC-101.", "FIC-101", 1.0),
        ("(FIC-101)", "FIC-101", 1.0),
        ("tags: FT-100, FIC-101, LV-2", "FIC-101", 1.0),
        ("FIC101", "FIC-101", 1.0),
    ],
)
def test_isa_tag_is_not_a_substring(answer: str, expected: str, score: float) -> None:
    assert grade_isa_5_1_tag(answer, expected)["score"] == score


@pytest.mark.parametrize(
    ("answer", "value", "unit"),
    [
        ("12 mA because the span is 16 mA", 12.0, "mA"),
        ("12 mA.", 12.0, "mA"),
        ("12 milliamps, confirmed", 12.0, "mA"),
        ("1.2e1 mA", 12.0, "mA"),
        ("25 deg C because ambient", 25.0, "degC"),
        ("25°C", 25.0, "degC"),
        ("100 kPa exactly", 100.0, "kPa"),
        ("12 m A because", 12.0, "mA"),
    ],
)
def test_loop_unit_stops_at_the_unit_word(answer: str, value: float, unit: str) -> None:
    result = grade_loop_math(answer, expected_value=value, expected_unit=unit, tolerance=0.02)
    assert result["score"] == 1.0, result


@pytest.mark.parametrize(
    "choice",
    [
        {"finish_reason": "length", "native_finish_reason": "max_tokens"},
        {"finish_reason": None, "native_finish_reason": "max_output_tokens"},
        {"finish_reason": "model_length", "native_finish_reason": "model_length"},
        {"finish_reason": "FINISH_REASON_MAX_TOKENS"},
        {"finish_reason": "stop", "native_finish_reason": "MAX_TOKENS"},
        {"finish_reason": " Length "},
    ],
)
def test_provider_truncation_reasons(tmp_path: Path, choice: dict) -> None:
    body = _openrouter_body(
        cost=0.01,
        finish_reason=choice.get("finish_reason"),
        native=choice.get("native_finish_reason"),
    )
    body["choices"][0].update(choice)
    with BudgetGuard(tmp_path / "b.sqlite") as budget:
        out = RunnerV17(budget=budget, transport=lambda _p: body).complete(
            RunnerConfig(model_id="m"),
            "q",
        )
    assert out["truncated"] is True
    assert out["error"] == TRUNCATED_RUNNER_ERROR


def test_incomplete_details_max_output_tokens(tmp_path: Path) -> None:
    body = _openrouter_body(cost=0.01, finish_reason="stop", native="stop")
    body["incomplete_details"] = {"reason": "max_output_tokens"}
    with BudgetGuard(tmp_path / "b.sqlite") as budget:
        out = RunnerV17(budget=budget, transport=lambda _p: body).complete(
            RunnerConfig(model_id="m"),
            "q",
        )
    assert out["truncated"] is True


def test_native_anthropic_stop_reason(tmp_path: Path) -> None:
    raw = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "stop_reason": "max_tokens",
        "stop_sequence": None,
        "content": [{"type": "text", "text": "cut off mid"}],
        "usage": {"input_tokens": 10, "output_tokens": 4096, "cost": 0.02},
    }
    with BudgetGuard(tmp_path / "b.sqlite") as budget:
        out = RunnerV17(budget=budget, transport=lambda _p: raw).complete(
            RunnerConfig(model_id="anthropic/claude-3.5-sonnet"),
            "q",
        )
    assert out["truncated"] is True
    assert out["finish_reason"] == "max_tokens"
    assert out["content"] == "cut off mid"
    assert out["usd_cost"] == pytest.approx(0.02)


@pytest.mark.parametrize(
    "reason",
    ["stop", "end_turn", "content_filter", "tool_calls", "SAFETY", "FINISH_REASON_STOP"],
)
def test_non_truncation_reasons_stay_clear(tmp_path: Path, reason: str) -> None:
    body = _openrouter_body(cost=0.01, finish_reason=reason, native=reason)
    with BudgetGuard(tmp_path / "b.sqlite") as budget:
        out = RunnerV17(budget=budget, transport=lambda _p: body).complete(
            RunnerConfig(model_id="m"),
            "q",
        )
    assert out["truncated"] is False
    assert out["error"] is None


def test_pareto_frontier_line_colors_and_regimes(tmp_path: Path) -> None:
    regimes = (
        "zero_shot_weights",
        "base_plus_rag",
        "cognitive_harness",
        "extended_reasoning",
    )
    footprints = ("edge_le_14b", "workstation_15_70b", "frontier_api")
    sovereignties = ("us_allied_open", "non_allied_open", "proprietary_api")
    rows: list[dict] = []
    for i, regime in enumerate(regimes):
        for j in range(3):
            rows.append(
                {
                    "model_id": f"m-{regime}-{j}",
                    "footprint_class": footprints[j],
                    "sovereignty_class": sovereignties[j],
                    "inference_regime": regime,
                    "overall_score": 0.3 + 0.15 * j + 0.01 * i,
                    "isa_score": 0.3,
                    "ci_95_lower": 0.2,
                    "ci_95_upper": 0.5,
                    "truncation_rate": 0.0,
                    "judge_kappa": 0.5,
                    "usd_per_1k_q": float(j),
                    "local_vram_gib": float(8 * (j + 1)),
                }
            )
    rows.append(
        {
            "model_id": "dominated",
            "footprint_class": "frontier_api",
            "sovereignty_class": "proprietary_api",
            "inference_regime": "zero_shot_weights",
            "overall_score": 0.2,
            "isa_score": 0.2,
            "ci_95_lower": 0.1,
            "ci_95_upper": 0.3,
            "truncation_rate": 0.0,
            "judge_kappa": 0.4,
            "usd_per_1k_q": 9.0,
            "local_vram_gib": 80.0,
        }
    )
    paths = PublishV17(tmp_path).write_pareto_plots(rows)
    for regime in regimes:
        svg = paths[f"accuracy_vs_usd_per_1k_{regime}_svg"].read_text()
        assert "Pareto frontier" in svg
        assert svg.lower().count("<path") >= 2
        assert "#2a7ac4" in svg.lower()
        assert "#c45e2a" in svg.lower()
    zero_shot = [row for row in rows if row["inference_regime"] == "zero_shot_weights"]
    points = [(float(row["usd_per_1k_q"]), float(row["overall_score"])) for row in zero_shot]
    assert all(zero_shot[i]["model_id"] != "dominated" for i in pareto_frontier(points))


@pytest.mark.parametrize("bad", ["vibes", "", "Zero_Shot_Weights", "extended-reasoning", None])
def test_invalid_inference_regime_rejected_on_json(tmp_path: Path, bad: object) -> None:
    row = {
        "model_id": "m",
        "footprint_class": "edge_le_14b",
        "sovereignty_class": "us_allied_open",
        "inference_regime": bad,
        "overall_score": 0.5,
        "isa_score": 0.5,
        "ci_95_lower": 0.4,
        "ci_95_upper": 0.6,
        "truncation_rate": 0.0,
        "judge_kappa": 0.5,
        "usd_per_1k_q": 0.0,
        "local_vram_gib": 8.0,
    }
    with pytest.raises(ValueError):
        PublishV17(tmp_path).write_results_json([row])
