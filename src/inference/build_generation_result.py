from inference.generation_result import GenerationResult
from model_factory import ModelBundle


def build_generation_result(
    model_bundle: ModelBundle,
    prompt: str,
    generated_text: str,
    generated_token_ids: list[int],
) -> GenerationResult:
    injection_diagnostics = (
        model_bundle.injection.diagnostics()
        if model_bundle.injection is not None
        else None
    )
    return GenerationResult(
        variant=model_bundle.variant,
        prompt=prompt,
        generated_text=generated_text,
        generated_token_ids=generated_token_ids,
        injection_diagnostics=injection_diagnostics,
    )
