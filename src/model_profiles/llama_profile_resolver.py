from pathlib import Path

from configuration.load_yaml_mapping import load_yaml_mapping
from model_profiles.model_profile_constants import LLAMA_PROVIDER
from model_profiles.model_profile_keys import (
    ARCHITECTURE_OVERRIDES,
    MODEL_ID,
    TOKENIZER_ID,
)
from model_profiles.resolved_model_profile import ResolvedModelProfile
from model_profiles.unknown_model_profile_error import UnknownModelProfileError


class LlamaProfileResolver:
    def __init__(self, profile_path: Path):
        self.profile_path = profile_path

    def resolve(self, profile_name: str) -> ResolvedModelProfile:
        profiles = load_yaml_mapping(self.profile_path)
        raw_profile = profiles.get(profile_name)

        if raw_profile is None:
            available_profiles = ", ".join(sorted(profiles))
            raise UnknownModelProfileError(
                f"Unknown Llama profile '{profile_name}'. "
                f"Available profiles: {available_profiles}"
            )

        return ResolvedModelProfile(
            provider=LLAMA_PROVIDER,
            name=profile_name,
            model_id=raw_profile[MODEL_ID],
            tokenizer_id=raw_profile[TOKENIZER_ID],
            architecture_overrides=dict(raw_profile[ARCHITECTURE_OVERRIDES]),
        )
