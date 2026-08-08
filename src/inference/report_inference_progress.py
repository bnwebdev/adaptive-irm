from inference.inference_progress_constants import (
    INFERENCE_PROGRESS_INTERVAL,
)
from model_factory import ModelVariant


def report_inference_progress(
    variant: ModelVariant,
    completed_request_count: int,
    total_request_count: int,
) -> None:
    if (
        completed_request_count % INFERENCE_PROGRESS_INTERVAL != 0
        and completed_request_count != total_request_count
    ):
        return

    print(
        f"[inference-progress] {variant.value}: "
        f"{completed_request_count}/{total_request_count} requests completed",
        flush=True,
    )
