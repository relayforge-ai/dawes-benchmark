"""Hybrid deterministic + cross-family dual-judge scorer (IUK v1.7).

Objective ISA-5.1 tags, numerical loop math, and PLC truth-table items are
graded at $0. Open-ended T3–T5 items route to a dual-judge ensemble with a
hard ban on same-family self-judging. Reports Cohen's kappa and bootstrap
95% CIs overall and per domain.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from .runner_v17 import normalize_family

JudgeFn = Callable[[Mapping[str, Any]], Mapping[str, Any]]

DOMAINS = ("isa_pid", "electronics", "plc", "process_safety")
OBJECTIVE_KINDS = ("isa_5_1_tag", "loop_math", "plc_truth_table")
OPEN_TIERS = ("T3", "T4", "T5")

JUDGE_MAX_TOKENS = 512
JUDGE_TEMPERATURE = 0.0

JUDGE_JSON_SCHEMA = {
    "type": "object",
    "required": ["score", "rationale", "judge_family"],
    "properties": {
        "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string"},
        "judge_family": {"type": "string"},
    },
    "additionalProperties": False,
}


class SelfJudgingError(AssertionError):
    """Raised when a judge family matches the examinee family."""


@dataclass(frozen=True)
class GradeResult:
    item_id: str
    domain: str
    score: float
    method: str
    details: Mapping[str, Any]
    exclude_from_collapse: bool = False


def _norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().upper())


def grade_isa_5_1_tag(answer: str, expected_tag: str) -> dict[str, Any]:
    """Deterministic ISA-5.1 tag match (letter-number-letter patterns)."""
    expected = _norm_text(expected_tag)
    observed = _norm_text(answer)
    # Whole-tag match only: "FIC-1010" or "PTIC-101" must not satisfy "FIC-101".
    tokens = re.findall(r"(?<![A-Z0-9])[A-Z]{1,4}-?\d{1,4}[A-Z]?(?![A-Z0-9])", observed)
    token_set = {t.replace("-", "") for t in tokens}
    hit = observed == expected or expected.replace("-", "") in token_set
    return {
        "score": 1.0 if hit else 0.0,
        "expected": expected,
        "observed": observed,
        "method": "deterministic_isa_5_1",
    }


_UNIT_ALIASES = {
    "MA": "MA",
    "MILLIAMPS": "MA",
    "MILLIAMP": "MA",
    "M A": "MA",
    "V": "V",
    "VOLTS": "V",
    "VOLT": "V",
    "PSI": "PSI",
    "PSIG": "PSIG",
    "KPA": "KPA",
    "DEG C": "DEGC",
    "DEGC": "DEGC",
    "C": "DEGC",
    "%": "PCT",
    "PCT": "PCT",
    "PERCENT": "PCT",
}


def _parse_number_unit(text: str) -> tuple[Optional[float], Optional[str]]:
    # Only known two-word units may span whitespace; otherwise "12 mA because"
    # would parse the unit as "MA BECAUSE".
    match = re.search(
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*"
        r"((?:deg\s*C|m\s+A)\b|[A-Za-z%°/]+)?",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        return None, None
    number = float(match.group(1))
    unit_raw = (match.group(2) or "").strip().upper().replace("°", "")
    unit_raw = re.sub(r"\s+", " ", unit_raw)
    unit = _UNIT_ALIASES.get(unit_raw, unit_raw or None)
    return number, unit


def grade_loop_math(
    answer: str,
    *,
    expected_value: float,
    expected_unit: str,
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Numerical loop math with absolute tolerance + unit check."""
    value, unit = _parse_number_unit(answer)
    expected_unit_n = _UNIT_ALIASES.get(
        expected_unit.strip().upper(), expected_unit.strip().upper()
    )
    if value is None:
        return {
            "score": 0.0,
            "method": "deterministic_loop_math",
            "reason": "no_numeric_parse",
        }
    value_ok = abs(value - float(expected_value)) <= float(tolerance)
    unit_ok = unit == expected_unit_n
    return {
        "score": 1.0 if (value_ok and unit_ok) else 0.0,
        "method": "deterministic_loop_math",
        "observed_value": value,
        "observed_unit": unit,
        "expected_value": expected_value,
        "expected_unit": expected_unit_n,
        "tolerance": tolerance,
        "value_ok": value_ok,
        "unit_ok": unit_ok,
    }


def grade_plc_truth_table(
    answer: str | Mapping[str, Any] | Sequence[Any],
    expected: Mapping[str, Any] | Sequence[Any],
) -> dict[str, Any]:
    """Deterministic PLC truth-table equality (JSON or dict/list)."""
    if isinstance(answer, str):
        try:
            parsed = json.loads(answer)
        except json.JSONDecodeError:
            # Allow compact row strings like "0,1,1,0"
            parsed = [p.strip() for p in answer.replace("|", ",").split(",")]
    else:
        parsed = answer

    def _canon(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
        if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            return [_canon(v) for v in obj]
        if isinstance(obj, str):
            s = obj.strip().lower()
            if s in {"1", "true", "t", "on", "high"}:
                return 1
            if s in {"0", "false", "f", "off", "low"}:
                return 0
            return s
        if isinstance(obj, bool):
            return int(obj)
        return obj

    ok = _canon(parsed) == _canon(expected)
    return {
        "score": 1.0 if ok else 0.0,
        "method": "deterministic_plc_truth_table",
        "observed": parsed,
        "expected": expected,
    }


def cohens_kappa(rater_a: Sequence[int], rater_b: Sequence[int]) -> float:
    """Cohen's kappa for categorical ratings (integer labels)."""
    if len(rater_a) != len(rater_b):
        raise ValueError("rater sequences must be equal length")
    n = len(rater_a)
    if n == 0:
        return float("nan")

    labels = sorted(set(rater_a) | set(rater_b))
    index = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    matrix = [[0 for _ in range(k)] for _ in range(k)]
    for a, b in zip(rater_a, rater_b):
        matrix[index[a]][index[b]] += 1

    po = sum(matrix[i][i] for i in range(k)) / n
    row = [sum(matrix[i][j] for j in range(k)) / n for i in range(k)]
    col = [sum(matrix[i][j] for i in range(k)) / n for j in range(k)]
    pe = sum(row[i] * col[i] for i in range(k))
    if abs(1.0 - pe) < 1e-15:
        return 1.0 if abs(po - 1.0) < 1e-15 else 0.0
    return (po - pe) / (1.0 - pe)


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap 95% CI for the mean; returns {lower, upper}."""
    if not values:
        return {"lower": float("nan"), "upper": float("nan"), "mean": float("nan")}

    arr = list(values)
    n = len(arr)
    # A mod-2^32 LCG reduced with ``% n`` has a low bit that strictly
    # alternates, collapsing resamples for even n; use Mersenne Twister.
    rng = random.Random(seed)

    means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _i in range(n):
            total += arr[rng.randrange(n)]
        means.append(total / n)

    means.sort()
    lo_idx = int(math.floor((alpha / 2.0) * n_resamples))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1
    lo_idx = max(0, min(n_resamples - 1, lo_idx))
    hi_idx = max(0, min(n_resamples - 1, hi_idx))
    return {
        "lower": means[lo_idx],
        "upper": means[hi_idx],
        "mean": sum(arr) / n,
    }


def assert_cross_family(examinee_family: str, judge_family: str) -> None:
    if not examinee_family or not judge_family:
        raise SelfJudgingError("examinee_family and judge_family are required")
    examinee = normalize_family(examinee_family)
    judge = normalize_family(judge_family)
    if not examinee or not judge:
        raise SelfJudgingError("examinee_family and judge_family are required")
    if examinee == judge:
        raise SelfJudgingError(
            f"judge_family={judge_family!r} must differ from "
            f"examinee_family={examinee_family!r}"
        )


def _parse_judge_json(raw: Mapping[str, Any] | str) -> dict[str, Any]:
    if isinstance(raw, Mapping) and "score" in raw:
        payload = dict(raw)
    else:
        text = raw if isinstance(raw, str) else json.dumps(raw)
        # Extract first JSON object if the model wrapped it.
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("judge response missing JSON object")
        payload = json.loads(match.group(0))

    for key in ("score", "rationale", "judge_family"):
        if key not in payload:
            raise ValueError(f"judge JSON missing required key {key!r}")
    score = float(payload["score"])
    if not (0.0 <= score <= 1.0):
        raise ValueError("judge score must be in [0, 1]")
    return {
        "score": score,
        "rationale": str(payload["rationale"]),
        "judge_family": str(payload["judge_family"]),
    }


def _assert_reported_family(parsed: Mapping[str, Any], bound: str) -> None:
    if normalize_family(str(parsed["judge_family"])) != normalize_family(bound):
        raise SelfJudgingError(
            f"judge reported family {parsed['judge_family']!r} but is "
            f"bound to {bound!r}"
        )


class ScorerV17:
    """Hybrid deterministic + dual-judge ensemble scorer."""

    def __init__(
        self,
        *,
        judge_a: Optional[JudgeFn] = None,
        judge_b: Optional[JudgeFn] = None,
        judge_a_family: Optional[str] = None,
        judge_b_family: Optional[str] = None,
        judge_max_tokens: int = JUDGE_MAX_TOKENS,
        judge_temperature: float = JUDGE_TEMPERATURE,
        bootstrap_resamples: int = 1000,
        bootstrap_seed: int = 42,
    ) -> None:
        if abs(judge_temperature - 0.0) > 1e-12:
            raise ValueError("judge temperature must be 0.0")
        if judge_max_tokens > JUDGE_MAX_TOKENS:
            raise ValueError(
                f"judge_max_tokens must be <= {JUDGE_MAX_TOKENS}"
            )
        # Judge families are bound by the operator, never taken from the
        # judge model's own (self-reported) output.
        if judge_a is not None or judge_b is not None:
            if not judge_a_family or not judge_b_family:
                raise ValueError(
                    "judge_a_family and judge_b_family are required with judges"
                )
            norm_a = normalize_family(judge_a_family)
            norm_b = normalize_family(judge_b_family)
            if not norm_a or not norm_b:
                raise ValueError(
                    "judge_a_family and judge_b_family are required with judges"
                )
            if norm_a == norm_b:
                raise SelfJudgingError(
                    "dual judges must come from two different model families"
                )
        self.judge_a = judge_a
        self.judge_b = judge_b
        self.judge_a_family = judge_a_family
        self.judge_b_family = judge_b_family
        self.judge_max_tokens = judge_max_tokens
        self.judge_temperature = judge_temperature
        self.bootstrap_resamples = bootstrap_resamples
        self.bootstrap_seed = bootstrap_seed

    def grade_item(
        self,
        item: Mapping[str, Any],
        answer: str,
        *,
        examinee_family: str,
        truncated: bool = False,
    ) -> GradeResult:
        item_id = str(item.get("id", "unknown"))
        domain = str(item.get("domain", "isa_pid"))
        if truncated:
            return GradeResult(
                item_id=item_id,
                domain=domain,
                score=float("nan"),
                method="truncated_excluded",
                details={"error": "TRUNCATED_RUNNER_ERROR"},
                exclude_from_collapse=True,
            )

        kind = item.get("kind") or item.get("grader")
        if kind == "isa_5_1_tag":
            details = grade_isa_5_1_tag(answer, str(item["expected_tag"]))
            return GradeResult(item_id, domain, details["score"], details["method"], details)
        if kind == "loop_math":
            details = grade_loop_math(
                answer,
                expected_value=float(item["expected_value"]),
                expected_unit=str(item["expected_unit"]),
                tolerance=float(item.get("tolerance", 0.01)),
            )
            return GradeResult(item_id, domain, details["score"], details["method"], details)
        if kind == "plc_truth_table":
            details = grade_plc_truth_table(answer, item["expected"])
            return GradeResult(item_id, domain, details["score"], details["method"], details)

        tier = str(item.get("tier", "")).upper()
        if tier in OPEN_TIERS or kind == "dual_judge":
            return self._dual_judge_grade(
                item=item,
                answer=answer,
                examinee_family=examinee_family,
                domain=domain,
                item_id=item_id,
            )

        raise ValueError(
            f"Unsupported item kind/tier for scoring: kind={kind!r} tier={tier!r}"
        )

    def _dual_judge_grade(
        self,
        *,
        item: Mapping[str, Any],
        answer: str,
        examinee_family: str,
        domain: str,
        item_id: str,
    ) -> GradeResult:
        if self.judge_a is None or self.judge_b is None:
            raise RuntimeError(
                "Dual-judge callables required for open-ended items; "
                "inject offline mocks — no live API spend by default."
            )
        assert self.judge_a_family is not None and self.judge_b_family is not None
        # Before any judge call, so a self-judging config never spends.
        assert_cross_family(examinee_family, self.judge_a_family)
        assert_cross_family(examinee_family, self.judge_b_family)

        request_base = {
            "item_id": item_id,
            "question": item.get("question") or item.get("prompt"),
            "reference": item.get("reference_answer"),
            "answer": answer,
            "examinee_family": examinee_family,
            "max_tokens": self.judge_max_tokens,
            "temperature": self.judge_temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "iuk_judge_v17",
                    "strict": True,
                    "schema": JUDGE_JSON_SCHEMA,
                },
            },
        }

        raw_a = self.judge_a({**request_base, "judge_slot": "a"})
        parsed_a = _parse_judge_json(raw_a)
        # A spoofed self-report must not bill the second judge.
        _assert_reported_family(parsed_a, self.judge_a_family)
        raw_b = self.judge_b({**request_base, "judge_slot": "b"})
        parsed_b = _parse_judge_json(raw_b)
        _assert_reported_family(parsed_b, self.judge_b_family)

        score = (parsed_a["score"] + parsed_b["score"]) / 2.0
        # Disagreement: absolute score gap > 0.25 on [0,1] → SME tie-break.
        disagreement = abs(parsed_a["score"] - parsed_b["score"]) > 0.25
        details = {
            "method": "dual_judge",
            "judge_a": parsed_a,
            "judge_b": parsed_b,
            "sme_tie_break_required": disagreement,
            "disagreement_abs": abs(parsed_a["score"] - parsed_b["score"]),
        }
        return GradeResult(item_id, domain, score, "dual_judge", details)

    def score_run(
        self,
        items: Sequence[Mapping[str, Any]],
        answers: Sequence[Mapping[str, Any]],
        *,
        examinee_family: str,
    ) -> dict[str, Any]:
        """Score a full run and compute kappa + bootstrap CIs."""
        by_id = {str(a.get("item_id") or a.get("id")): a for a in answers}
        grades: list[GradeResult] = []
        judge_pairs_a: list[int] = []
        judge_pairs_b: list[int] = []
        disagreements: list[str] = []

        for item in items:
            item_id = str(item["id"])
            ans = by_id.get(item_id, {})
            grade = self.grade_item(
                item,
                str(ans.get("content", ans.get("answer", ""))),
                examinee_family=examinee_family,
                truncated=bool(ans.get("truncated")),
            )
            grades.append(grade)
            if grade.method == "dual_judge":
                a_score = grade.details["judge_a"]["score"]
                b_score = grade.details["judge_b"]["score"]
                # Discretize to 0/1 for kappa (threshold 0.5).
                judge_pairs_a.append(1 if a_score >= 0.5 else 0)
                judge_pairs_b.append(1 if b_score >= 0.5 else 0)
                if grade.details.get("sme_tie_break_required"):
                    disagreements.append(item_id)

        scored = [g for g in grades if not g.exclude_from_collapse and not math.isnan(g.score)]
        scores = [g.score for g in scored]
        overall_ci = bootstrap_mean_ci(
            scores,
            n_resamples=self.bootstrap_resamples,
            seed=self.bootstrap_seed,
        )

        per_domain: dict[str, Any] = {}
        for domain in DOMAINS:
            domain_scores = [g.score for g in scored if g.domain == domain]
            per_domain[domain] = {
                "n": len(domain_scores),
                "mean": (sum(domain_scores) / len(domain_scores)) if domain_scores else float("nan"),
                "ci_95": bootstrap_mean_ci(
                    domain_scores,
                    n_resamples=self.bootstrap_resamples,
                    seed=self.bootstrap_seed,
                ),
            }

        kappa = (
            cohens_kappa(judge_pairs_a, judge_pairs_b)
            if judge_pairs_a
            else float("nan")
        )

        truncated_n = sum(1 for g in grades if g.exclude_from_collapse)
        return {
            "examinee_family": examinee_family,
            "grades": [
                {
                    "item_id": g.item_id,
                    "domain": g.domain,
                    "score": g.score,
                    "method": g.method,
                    "details": dict(g.details),
                    "exclude_from_collapse": g.exclude_from_collapse,
                }
                for g in grades
            ],
            "overall_score": overall_ci["mean"],
            "ci_95": {"lower": overall_ci["lower"], "upper": overall_ci["upper"]},
            "per_domain": per_domain,
            "judge_kappa": kappa,
            "sme_tie_break_items": disagreements,
            "truncation_rate": truncated_n / (len(grades) or 1),
            "n_scored": len(scored),
            "n_truncated": truncated_n,
        }
