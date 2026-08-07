from dataclasses import dataclass
from pathlib import Path

from configuration.generation_request import GenerationRequest


@dataclass(frozen=True)
class InferenceSpec:
    max_new_tokens: int = 100
    do_sample: bool = True
    temperature: float | None = None
    top_p: float | None = None
    repetition_penalty: float | None = None
    prompts: tuple[str, ...] = ()
    requests: tuple[GenerationRequest, ...] = ()
    dataset_path: Path | None = None
