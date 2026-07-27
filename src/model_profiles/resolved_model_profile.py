from dataclasses import dataclass
from typing import Any

from model_profiles.model_profile_keys import (
    HIDDEN_SIZE,
    MAXIMUM_POSITION_EMBEDDINGS,
    NUMBER_OF_HIDDEN_LAYERS,
)


@dataclass(frozen=True)
class ResolvedModelProfile:
    provider: str
    name: str
    model_id: str
    tokenizer_id: str
    architecture_overrides: dict[str, Any]

    @property
    def hidden_size(self) -> int:
        return int(self.architecture_overrides[HIDDEN_SIZE])

    @property
    def number_of_hidden_layers(self) -> int:
        return int(self.architecture_overrides[NUMBER_OF_HIDDEN_LAYERS])

    @property
    def maximum_sequence_length(self) -> int:
        return int(self.architecture_overrides[MAXIMUM_POSITION_EMBEDDINGS])
