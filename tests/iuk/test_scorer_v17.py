"""Offline tests for hybrid deterministic + dual-judge scorer."""

from __future__ import annotations

import pytest

from src.iuk.scorer_v17 import (
    SelfJudgingError,
    ScorerV17,
    assert_cross_family,
    bootstrap_mean_ci,
    cohens_kappa,
    grade_isa_5_1_tag,
    grade_loop_math,
    grade_plc_truth_table,
)


def test_deterministic_graders_zero_spend() -> None:
    assert grade_isa_5_1_tag("FIC-101", "FIC-101")["score"] == 1.0
    assert grade_isa_5_1_tag("wrong", "FIC-101")["score"] == 0.0

    math_ok = grade_loop_math(
        "12.0 mA", expected_value=12.0, expected_unit="mA", tolerance=0.05
    )
    assert math_ok["score"] == 1.0
    math_bad_unit = grade_loop_math(
        "12.0 V", expected_value=12.0, expected_unit="mA", tolerance=0.05
    )
    assert math_bad_unit["score"] == 0.0

    table = grade_plc_truth_table(
        {"out": [0, 1, 1, 0]},
        {"out": [0, 1, 1, 0]},
    )
    assert table["score"] == 1.0


def test_self_judging_raises() -> None:
    with pytest.raises(SelfJudgingError):
        assert_cross_family("openai", "openai")

    calls = {"n": 0}

    def judge_same(_req):
        calls["n"] += 1
        return {"score": 1.0, "rationale": "ok", "judge_family": "anthropic"}

    scorer = ScorerV17(
        judge_a=judge_same,
        judge_b=judge_same,
        judge_a_family="anthropic",
        judge_b_family="openai",
    )
    with pytest.raises(SelfJudgingError):
        scorer.grade_item(
            {
                "id": "T3-1",
                "tier": "T3",
                "domain": "process_safety",
                "question": "Explain LOTO isolation verification.",
                "reference_answer": "Verify zero energy state.",
            },
            "Always verify zero energy before work.",
            examinee_family="anthropic",
        )
    assert calls["n"] == 0


def test_cohens_kappa_matches_reference() -> None:
    # Classic 2x2 contingency → kappa = 0.4
    # agree-1:20, (1,0):5, (0,1):10, agree-0:15
    rater_a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    rater_b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohens_kappa(rater_a, rater_b) == pytest.approx(0.4)


def test_bootstrap_ci_matches_normal_approximation() -> None:
    values = [0.0, 0.25, 0.5, 0.75, 1.0, 0.4, 0.6, 0.8, 0.2, 0.9]
    ci = bootstrap_mean_ci(values, n_resamples=4000, seed=42)
    mean = sum(values) / len(values)
    sd = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    half = 1.96 * sd / len(values) ** 0.5
    assert ci["mean"] == pytest.approx(0.54)
    assert ci["lower"] == pytest.approx(mean - half, abs=0.03)
    assert ci["upper"] == pytest.approx(mean + half, abs=0.03)
    assert ci["lower"] == bootstrap_mean_ci(values, n_resamples=4000, seed=42)["lower"]


@pytest.mark.parametrize("n", [2, 4, 8, 10, 16, 64])
def test_bootstrap_ci_not_degenerate_for_even_n(n: int) -> None:
    values = [float(i % 2) for i in range(n)]
    ci = bootstrap_mean_ci(values, n_resamples=1000, seed=42)
    assert ci["upper"] - ci["lower"] > 0.0


def test_dual_judge_kappa_and_domain_ci() -> None:
    answers_scores = {
        "a": (0.9, 0.8),
        "b": (0.2, 0.1),
        "c": (0.7, 0.75),
        "d": (0.9, 0.2),  # disagreement → SME flag
    }

    def make_judge(slot: str):
        def _judge(req):
            item_id = req["item_id"]
            pair = answers_scores[item_id]
            score = pair[0] if slot == "a" else pair[1]
            return {
                "score": score,
                "rationale": f"{slot}",
                "judge_family": "openai" if slot == "a" else "google",
            }

        return _judge

    scorer = ScorerV17(
        judge_a=make_judge("a"),
        judge_b=make_judge("b"),
        judge_a_family="openai",
        judge_b_family="google",
        bootstrap_resamples=1000,
        bootstrap_seed=42,
    )
    items = [
        {
            "id": "a",
            "tier": "T3",
            "domain": "isa_pid",
            "question": "q",
            "reference_answer": "r",
        },
        {
            "id": "b",
            "tier": "T4",
            "domain": "electronics",
            "question": "q",
            "reference_answer": "r",
        },
        {
            "id": "c",
            "tier": "T5",
            "domain": "plc",
            "question": "q",
            "reference_answer": "r",
        },
        {
            "id": "d",
            "tier": "T3",
            "domain": "process_safety",
            "question": "q",
            "reference_answer": "r",
        },
    ]
    answers = [
        {"item_id": "a", "content": "ans"},
        {"item_id": "b", "content": "ans"},
        {"item_id": "c", "content": "ans"},
        {"item_id": "d", "content": "ans"},
    ]
    result = scorer.score_run(items, answers, examinee_family="anthropic")
    assert "d" in result["sme_tie_break_items"]
    assert 0.0 <= result["judge_kappa"] <= 1.0
    assert "lower" in result["ci_95"] and "upper" in result["ci_95"]
    assert set(result["per_domain"]) >= {
        "isa_pid",
        "electronics",
        "plc",
        "process_safety",
    }
    for domain_stats in result["per_domain"].values():
        assert "lower" in domain_stats["ci_95"]
        assert "upper" in domain_stats["ci_95"]


def test_truncated_excluded_from_collapse_scoring() -> None:
    scorer = ScorerV17()
    grade = scorer.grade_item(
        {"id": "x", "kind": "isa_5_1_tag", "expected_tag": "FIC-101", "domain": "isa_pid"},
        "FIC-101",
        examinee_family="openai",
        truncated=True,
    )
    assert grade.exclude_from_collapse is True
    assert grade.method == "truncated_excluded"


def _judge(family: str, score: float = 1.0):
    return lambda _req: {"score": score, "rationale": "", "judge_family": family}


def test_self_reported_judge_family_cannot_bypass_binding() -> None:
    scorer = ScorerV17(
        judge_a=_judge("not-anthropic"),
        judge_b=_judge("google"),
        judge_a_family="openai",
        judge_b_family="google",
    )
    with pytest.raises(SelfJudgingError, match="bound to"):
        scorer.grade_item({"id": "1", "tier": "T3"}, "a", examinee_family="xai")


def test_family_aliases_count_as_self_judging() -> None:
    scorer = ScorerV17(
        judge_a=_judge("anthropic"),
        judge_b=_judge("openai"),
        judge_a_family="anthropic",
        judge_b_family="openai",
    )
    with pytest.raises(SelfJudgingError):
        scorer.grade_item({"id": "1", "tier": "T3"}, "a", examinee_family="claude")


def test_dual_judges_must_differ_from_each_other() -> None:
    with pytest.raises(SelfJudgingError):
        ScorerV17(
            judge_a=_judge("openai"),
            judge_b=_judge("openai"),
            judge_a_family="openai",
            judge_b_family="gpt",
        )
    with pytest.raises(ValueError):
        ScorerV17(judge_a=_judge("openai"), judge_b=_judge("google"))


def test_isa_tag_requires_whole_tag() -> None:
    assert grade_isa_5_1_tag("FIC-1010", "FIC-101")["score"] == 0.0
    assert grade_isa_5_1_tag("PTIC-101", "TIC-101")["score"] == 0.0
    assert grade_isa_5_1_tag("The controller is FIC-101 on feed", "FIC-101")["score"] == 1.0
    assert grade_isa_5_1_tag("FIC101", "FIC-101")["score"] == 1.0


def test_loop_math_unit_ignores_trailing_words() -> None:
    assert grade_loop_math("12 mA because span", expected_value=12, expected_unit="mA")["score"] == 1.0
    assert grade_loop_math("25 deg C", expected_value=25, expected_unit="degC")["score"] == 1.0
    assert grade_loop_math("25 °C", expected_value=25, expected_unit="degC")["score"] == 1.0
