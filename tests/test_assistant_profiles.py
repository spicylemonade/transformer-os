from __future__ import annotations

from transformer_os.runtime.assistant_profiles import DEFAULT_ASSISTANT_PROFILE, get_assistant_profile


def test_default_assistant_profile_is_available() -> None:
    profile = get_assistant_profile(DEFAULT_ASSISTANT_PROFILE)

    assert profile.name == DEFAULT_ASSISTANT_PROFILE
    assert profile.provider == "transformers"
    assert profile.model_name_or_path
