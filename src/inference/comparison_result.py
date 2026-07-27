from dataclasses import dataclass

from inference.generation_result import GenerationResult


@dataclass(frozen=True)
class ComparisonResult:
    prompt: str
    base_result: GenerationResult
    irm_result: GenerationResult
