from dataclasses import dataclass
from typing import Any

from model_factory import ModelVariant


@dataclass(frozen=True)
class GenerationResult:
    variant: ModelVariant
    prompt: str
    generated_text: str
    generated_token_ids: list[int]
    injection_diagnostics: dict[str, Any] | None
