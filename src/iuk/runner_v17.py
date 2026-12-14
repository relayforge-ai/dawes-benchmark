"""SOP v2.0 compliant OpenRouter + local IUK runner (v1.7).

Enforces temperature=0.0, minimum max_tokens, pinned OpenRouter provider
routing (allow_fallbacks=false), static-prefix message layout for prompt
caching, truncation tagging, and inference_regime labels.

Live HTTP transport is injected; default offline mode never spends.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, MutableMapping, Optional, Sequence

from .budget_guard import BudgetExceededError, BudgetGuard

TRUNCATED_RUNNER_ERROR = "TRUNCATED_RUNNER_ERROR"

# OpenRouter normalizes truncation to "length". Native values still arrive in
# ``native_finish_reason`` / ``stop_reason`` (Anthropic "max_tokens", Gemini
# "MAX_TOKENS" or "FINISH_REASON_MAX_TOKENS", Mistral "model_length", OpenAI
# "max_output_tokens").
TRUNCATION_FINISH_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "max_output_tokens",
        "model_length",
        "finish_reason_max_tokens",
        "max_tokens_reached",
    }
)


class UnpricedResponseError(BudgetExceededError):
    """A billed response carried no cost and no positive estimate was given."""

INFERENCE_REGIMES = (
    "zero_shot_weights",
    "base_plus_rag",
    "cognitive_harness",
    "extended_reasoning",
)

DEFAULT_PROVIDER_ORDER = ("Together", "Fireworks", "DeepInfra")
MIN_MAX_TOKENS = 4096
MIN_MAX_TOKENS_REASONING = 8192
DEFAULT_TEMPERATURE = 0.0

# Families used for sovereignty / judge cross-checks (examinee side).
MODEL_FAMILY_HINTS = {
    "anthropic": "anthropic",
    "claude": "anthropic",
    "openai": "openai",
    "gpt": "openai",
    "o1": "openai",
    "o3": "openai",
    "google": "google",
    "gemini": "google",
    "xai": "xai",
    "grok": "xai",
    "mistral": "mistral",
    "meta": "meta",
    "llama": "meta",
    "qwen": "qwen",
    "deepseek": "deepseek",
    "chatgpt": "openai",
    "sonnet": "anthropic",
    "haiku": "anthropic",
    "opus": "anthropic",
}

# Letters that render as Latin and are used to spoof a family string.
_FAMILY_CONFUSABLES = str.maketrans(
    {
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
        "\u0455": "s",
        "\u03b1": "a",
        "\u03bf": "o",
    }
)


TransportFn = Callable[[Mapping[str, Any]], Mapping[str, Any]]


@dataclass
class RunnerConfig:
    """Configuration for a single examinee run."""

    model_id: str
    inference_regime: str = "zero_shot_weights"
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: Optional[int] = None
    is_reasoning_model: bool = False
    provider_order: Sequence[str] = field(
        default_factory=lambda: list(DEFAULT_PROVIDER_ORDER)
    )
    allow_fallbacks: bool = False
    system_prefix: str = (
        "You are an industrial instrumentation & controls examinee. "
        "Answer precisely. Prefer standards-correct terminology."
    )
    static_cache_prefix: str = (
        "IUK_STATIC_PREFIX_V17\n"
        "Domain: industrial I&C / PLC / process safety.\n"
        "Instructions remain identical across items for OpenRouter caching."
    )
    run_id: Optional[str] = None
    examinee_family: Optional[str] = None


def _canonicalize_family_text(family: str) -> str:
    """Lowercase, drop invisible characters, fold homoglyphs."""
    text = unicodedata.normalize("NFKC", str(family)).lower().translate(_FAMILY_CONFUSABLES)
    cleaned = "".join(
        ch for ch in text if unicodedata.category(ch) not in {"Cf", "Cc"}
    )
    return cleaned.strip()


def _match_known_family(family: str) -> Optional[str]:
    """Map an alias or model id onto a canonical family, if one is known."""
    key = _canonicalize_family_text(family)
    if not key:
        return None
    if key in MODEL_FAMILY_HINTS:
        return MODEL_FAMILY_HINTS[key]
    tokens = re.findall(r"[a-z0-9]+", key)
    for token in tokens:
        if token in MODEL_FAMILY_HINTS:
            return MODEL_FAMILY_HINTS[token]
    hints = sorted(MODEL_FAMILY_HINTS.items(), key=lambda item: len(item[0]), reverse=True)
    for token in tokens:
        for needle, family_name in hints:
            if token.startswith(needle):
                return family_name
    for token in tokens:
        for needle, family_name in hints:
            if len(needle) >= 3 and needle in token:
                return family_name
    return None


def normalize_family(family: str) -> str:
    """Canonical family for aliases such as ``claude-3.5-sonnet`` -> ``anthropic``."""
    key = _canonicalize_family_text(family)
    matched = _match_known_family(key)
    return matched if matched is not None else key


def infer_model_family(model_id: str) -> str:
    """Best-effort family tag from a model identifier string."""
    matched = _match_known_family(model_id)
    if matched is not None:
        return matched
    lowered = _canonicalize_family_text(model_id)
    if "/" in lowered:
        return lowered.split("/", 1)[0]
    return lowered.split("-", 1)[0] or lowered


def resolve_max_tokens(
    *,
    max_tokens: Optional[int],
    is_reasoning_model: bool,
) -> int:
    minimum = MIN_MAX_TOKENS_REASONING if is_reasoning_model else MIN_MAX_TOKENS
    if max_tokens is None:
        return minimum
    if max_tokens < minimum:
        raise ValueError(
            f"max_tokens={max_tokens} below SOP minimum {minimum} "
            f"(reasoning={is_reasoning_model})"
        )
    return int(max_tokens)


def build_cached_messages(
    *,
    system_prefix: str,
    static_cache_prefix: str,
    user_content: str,
    rag_context: Optional[str] = None,
    harness_notes: Optional[str] = None,
) -> list[dict[str, str]]:
    """Structured static-prefix layout for OpenRouter prompt caching.

    Order is intentional: immutable system + static cache block first,
    then optional regime-specific blocks, then the variable user item.
    """
    system_parts = [system_prefix.strip(), static_cache_prefix.strip()]
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(system_parts)},
    ]
    if rag_context:
        messages.append(
            {
                "role": "system",
                "content": f"RAG_CONTEXT\n{rag_context.strip()}",
            }
        )
    if harness_notes:
        messages.append(
            {
                "role": "system",
                "content": f"COGNITIVE_HARNESS\n{harness_notes.strip()}",
            }
        )
    messages.append({"role": "user", "content": user_content})
    return messages


def build_openrouter_payload(
    config: RunnerConfig,
    messages: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """Build a SOP v2.0 OpenRouter chat-completions body."""
    if abs(config.temperature - DEFAULT_TEMPERATURE) > 1e-12:
        raise ValueError("SOP v2.0 requires temperature=0.0")
    if config.allow_fallbacks:
        raise ValueError("SOP v2.0 requires allow_fallbacks=false")
    if config.inference_regime not in INFERENCE_REGIMES:
        raise ValueError(
            f"Unknown inference_regime={config.inference_regime!r}; "
            f"expected one of {INFERENCE_REGIMES}"
        )

    max_tokens = resolve_max_tokens(
        max_tokens=config.max_tokens,
        is_reasoning_model=config.is_reasoning_model
        or config.inference_regime == "extended_reasoning",
    )
    return {
        "model": config.model_id,
        "messages": list(messages),
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": max_tokens,
        "provider": {
            "order": list(config.provider_order),
            "allow_fallbacks": False,
        },
        "usage": {"include": True},
    }


class RunnerV17:
    """IUK v1.7 runner with budget guard and truncation tagging."""

    def __init__(
        self,
        *,
        budget: BudgetGuard,
        transport: Optional[TransportFn] = None,
        default_usd_estimate: float = 0.0,
    ) -> None:
        self.budget = budget
        self.transport = transport
        self.default_usd_estimate = float(default_usd_estimate)

    def _require_transport(self) -> TransportFn:
        if self.transport is None:
            raise RuntimeError(
                "No transport configured. Inject a mock/offline transport; "
                "live OpenRouter calls are not performed by default ($0 spend)."
            )
        return self.transport

    def complete(
        self,
        config: RunnerConfig,
        user_content: str,
        *,
        rag_context: Optional[str] = None,
        harness_notes: Optional[str] = None,
        estimated_usd: Optional[float] = None,
        usage_usd_cost: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run one completion under the budget kill-switch."""
        if config.inference_regime not in INFERENCE_REGIMES:
            raise ValueError(
                f"Unknown inference_regime={config.inference_regime!r}"
            )

        estimate = (
            self.default_usd_estimate
            if estimated_usd is None
            else float(estimated_usd)
        )

        messages = build_cached_messages(
            system_prefix=config.system_prefix,
            static_cache_prefix=config.static_cache_prefix,
            user_content=user_content,
            rag_context=rag_context
            if config.inference_regime == "base_plus_rag"
            else None,
            harness_notes=harness_notes
            if config.inference_regime == "cognitive_harness"
            else None,
        )
        payload = build_openrouter_payload(config, messages)
        transport = self._require_transport()
        run_id = config.run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

        with self.budget.billing_lock():
            self.budget.check_before_request(estimated_usd=estimate)
            raw = dict(transport(payload))
            usage = _extract_usage(raw)
            reported_cost = (
                usage_usd_cost
                if usage_usd_cost is not None
                else _extract_cost(usage)
            )
            usd_cost = float(reported_cost if reported_cost is not None else estimate)
            self.budget.record_spend(
                run_id=run_id,
                provider="openrouter",
                model_id=config.model_id,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                cached_tokens=int(usage.get("cached_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                usd_cost=usd_cost,
            )
            if reported_cost is None and estimate <= 0.0:
                raise UnpricedResponseError(
                    "Response carried no usage.cost and estimated_usd=0; "
                    "refusing to continue with an unpriced ledger entry."
                )

        finish_reason = _extract_finish_reason(raw)
        content = _extract_content(raw)
        truncated = any(_is_truncation_reason(reason) for reason in _truncation_signals(raw))

        result: dict[str, Any] = {
            "run_id": run_id,
            "model_id": config.model_id,
            "examinee_family": config.examinee_family
            or infer_model_family(config.model_id),
            "inference_regime": config.inference_regime,
            "finish_reason": finish_reason,
            "content": content,
            "usage": usage,
            "usd_cost": usd_cost,
            "payload_echo": {
                "temperature": payload["temperature"],
                "max_tokens": payload["max_tokens"],
                "provider": payload["provider"],
            },
            "messages": messages,
            "truncated": truncated,
            "error": TRUNCATED_RUNNER_ERROR if truncated else None,
            # Truncations are excluded from knowledge-zero collapse scoring.
            "exclude_from_knowledge_zero_collapse": truncated,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

        if config.inference_regime == "extended_reasoning":
            result["reasoning_tokens"] = int(
                usage.get(
                    "reasoning_tokens",
                    usage.get("completion_tokens_details", {}).get(
                        "reasoning_tokens", 0
                    )
                    if isinstance(
                        usage.get("completion_tokens_details"), Mapping
                    )
                    else 0,
                )
            )
        return result

    def run_items(
        self,
        config: RunnerConfig,
        items: Sequence[Mapping[str, Any]],
        *,
        estimated_usd_per_item: float = 0.0,
    ) -> dict[str, Any]:
        """Run many items; collect truncation rate separately."""
        outputs: list[dict[str, Any]] = []
        truncated = 0
        for item in items:
            out = self.complete(
                config,
                user_content=str(item["prompt"]),
                rag_context=item.get("rag_context"),
                harness_notes=item.get("harness_notes"),
                estimated_usd=estimated_usd_per_item,
                usage_usd_cost=item.get("usd_cost"),
            )
            out["item_id"] = item.get("id")
            if out["truncated"]:
                truncated += 1
            outputs.append(out)

        n = len(outputs) or 1
        return {
            "model_id": config.model_id,
            "inference_regime": config.inference_regime,
            "results": outputs,
            "truncation_rate": truncated / n,
            "truncated_count": truncated,
            "completed_count": len(outputs) - truncated,
        }


def _extract_finish_reason(raw: Mapping[str, Any]) -> Optional[str]:
    choices = raw.get("choices") or []
    source: Mapping[str, Any] = (
        choices[0] if choices and isinstance(choices[0], Mapping) else raw
    )
    for key in ("finish_reason", "native_finish_reason", "stop_reason"):
        value = source.get(key)
        if value:
            return str(value)
    return None


def _reason_key(reason: object) -> str:
    return str(reason).strip().lower().replace("-", "_").replace(" ", "_")


def _is_truncation_reason(reason: object) -> bool:
    if reason is None:
        return False
    key = _reason_key(reason)
    if not key:
        return False
    if key in TRUNCATION_FINISH_REASONS:
        return True
    # Prefixed provider enums, e.g. FINISH_REASON_MAX_TOKENS.
    return key.startswith("finish_reason_") and (
        key.endswith("max_tokens")
        or key.endswith("max_output_tokens")
        or key.endswith("model_length")
        or key == "finish_reason_length"
    )


def _truncation_signals(raw: Mapping[str, Any]) -> list[object]:
    """Finish signals from OpenRouter choices and from native provider bodies."""
    signals: list[object] = []

    def add(value: object) -> None:
        if value is None:
            return
        if isinstance(value, str) and not value.strip():
            return
        signals.append(value)

    choices = raw.get("choices") or []
    if choices and isinstance(choices[0], Mapping):
        choice = choices[0]
        for key in ("finish_reason", "native_finish_reason", "stop_reason"):
            add(choice.get(key))
    for key in ("finish_reason", "native_finish_reason", "stop_reason"):
        add(raw.get(key))
    incomplete = raw.get("incomplete_details")
    if isinstance(incomplete, Mapping):
        add(incomplete.get("reason"))
    return signals


def _extract_cost(usage: Mapping[str, Any]) -> Optional[float]:
    """OpenRouter usage accounting reports USD in ``usage.cost``."""
    for key in ("cost", "usd_cost"):
        value = usage.get(key)
        if value is not None:
            return float(value)
    return None


def _coerce_text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, Mapping) else str(part)
            for part in content
        )
    return str(content or "")


def _extract_content(raw: Mapping[str, Any]) -> str:
    choices = raw.get("choices") or []
    if not choices:
        return _coerce_text(raw.get("content", ""))
    message = choices[0].get("message") or {}
    return _coerce_text(message.get("content", ""))


def _extract_usage(raw: Mapping[str, Any]) -> MutableMapping[str, Any]:
    usage = raw.get("usage") or {}
    if not isinstance(usage, MutableMapping):
        usage = dict(usage)
    # Normalize OpenRouter prompt-cache fields.
    if "cached_tokens" not in usage:
        prompt_details = usage.get("prompt_tokens_details") or {}
        if isinstance(prompt_details, Mapping):
            usage["cached_tokens"] = int(prompt_details.get("cached_tokens", 0))
        else:
            usage["cached_tokens"] = 0
    return usage


def offline_echo_transport(response: Mapping[str, Any]) -> TransportFn:
    """Factory returning a fixed offline response (zero live API spend)."""

    def _transport(_payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return json.loads(json.dumps(response))

    return _transport
