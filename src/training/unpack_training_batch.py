import torch


def unpack_training_batch(
    batch: tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    if len(batch) == 3:
        input_ids, attention_mask, labels = batch
        return input_ids, attention_mask, labels, None
    if len(batch) == 4:
        input_ids, attention_mask, labels, context_signals = batch
        return input_ids, attention_mask, labels, context_signals
    raise ValueError(
        "Training batch must contain either 3 tensors "
        "(input_ids, attention_mask, labels) or 4 tensors "
        "with context_signals"
    )
