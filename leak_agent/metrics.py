"""Timing and provider-reported token usage for an audit."""

from dataclasses import dataclass
from typing import Literal

from openai.types.completion_usage import CompletionUsage


@dataclass(frozen=True)
class ReviewCall:
    phase: Literal["initial", "follow_up"]
    elapsed_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None

    @classmethod
    def from_usage(
        cls, phase: Literal["initial", "follow_up"], seconds: float, usage: CompletionUsage | None,
    ) -> "ReviewCall":
        if usage is None:
            return cls(phase, round(seconds, 6))
        inputs = getattr(usage, "prompt_tokens_details", None)
        outputs = getattr(usage, "completion_tokens_details", None)
        return cls(
            phase=phase, elapsed_seconds=round(seconds, 6),
            input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            cached_input_tokens=getattr(inputs, "cached_tokens", None),
            cache_write_tokens=getattr(inputs, "cache_write_tokens", None),
            reasoning_tokens=getattr(outputs, "reasoning_tokens", None),
        )


def summarize(calls: list[ReviewCall], elapsed_seconds: float | None) -> dict[str, int | float | None]:
    """Sum reported usage only. No calls cost zero tokens, missing usage is unknown."""
    missing = sum(call.total_tokens is None for call in calls)
    has_counts = not calls or missing < len(calls)
    return {
        "elapsed_seconds": round(elapsed_seconds, 6) if elapsed_seconds is not None else None,
        "model_seconds": round(sum(call.elapsed_seconds for call in calls), 6),
        "model_calls": len(calls),
        "calls_without_usage": missing,
        "input_tokens": sum(call.input_tokens or 0 for call in calls) if has_counts else None,
        "output_tokens": sum(call.output_tokens or 0 for call in calls) if has_counts else None,
        "total_tokens": sum(call.total_tokens or 0 for call in calls) if has_counts else None,
    }
