from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AssistantProfile:
    name: str
    model_name_or_path: str
    provider: str
    max_new_tokens: int
    description: str


DEFAULT_ASSISTANT_PROFILE = "qwen-0.5b"

ASSISTANT_PROFILES: dict[str, AssistantProfile] = {
    "qwen-0.5b": AssistantProfile(
        name="qwen-0.5b",
        model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
        provider="transformers",
        max_new_tokens=96,
        description="Recommended local assistant shell profile using Qwen2.5 0.5B Instruct.",
    ),
    "smollm2-360m": AssistantProfile(
        name="smollm2-360m",
        model_name_or_path="HuggingFaceTB/SmolLM2-360M-Instruct",
        provider="transformers",
        max_new_tokens=96,
        description="Faster fallback local assistant shell profile using SmolLM2 360M Instruct.",
    ),
}


def get_assistant_profile(name: str) -> AssistantProfile:
    try:
        return ASSISTANT_PROFILES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(ASSISTANT_PROFILES))
        raise ValueError(f"Unknown assistant profile `{name}`. Expected one of: {choices}") from exc
