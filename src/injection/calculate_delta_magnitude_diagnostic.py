import torch

from injection.diagnostic_constants import DELTA_NORM
from injection.diagnostic_constants import DELTA_TO_HIDDEN_RATIO
from injection.diagnostic_constants import HIDDEN_STATE_NORM
from injection.diagnostic_constants import NORM_RATIO_EPSILON


def calculate_delta_magnitude_diagnostic(
    layer_delta: torch.Tensor,
    hidden_states: torch.Tensor,
) -> dict[str, float]:
    delta_norm = torch.linalg.vector_norm(
        layer_delta.detach()
    ).item()
    hidden_state_norm = torch.linalg.vector_norm(
        hidden_states.detach()
    ).item()
    delta_to_hidden_ratio = delta_norm / max(
        hidden_state_norm,
        NORM_RATIO_EPSILON,
    )
    return {
        DELTA_NORM: delta_norm,
        HIDDEN_STATE_NORM: hidden_state_norm,
        DELTA_TO_HIDDEN_RATIO: delta_to_hidden_ratio,
    }
