from typing import Any

from injection.diagnostic_constants import DELTA_NORM
from injection.diagnostic_constants import DELTA_TO_HIDDEN_RATIO
from injection.diagnostic_constants import HIDDEN_STATE_NORM
from injection.diagnostic_constants import LATEST_LAYER_DIAGNOSTICS


def format_layer_diagnostics(
    injection_diagnostics: dict[str, Any] | None,
) -> str:
    if injection_diagnostics is None:
        return "[irm-diagnostics] unavailable"

    latest_layer_diagnostics = injection_diagnostics.get(
        LATEST_LAYER_DIAGNOSTICS,
        {},
    )
    formatted_layers = []
    for layer_index, layer_diagnostic in sorted(
        latest_layer_diagnostics.items()
    ):
        if layer_diagnostic is None:
            formatted_layers.append(
                f"layer {layer_index}: not applied"
            )
            continue
        formatted_layers.append(
            f"layer {layer_index}: "
            f"delta_norm={layer_diagnostic[DELTA_NORM]:.6g}, "
            f"hidden_state_norm="
            f"{layer_diagnostic[HIDDEN_STATE_NORM]:.6g}, "
            f"ratio="
            f"{layer_diagnostic[DELTA_TO_HIDDEN_RATIO]:.6g}"
        )

    if not formatted_layers:
        return "[irm-diagnostics] no target layers"
    return "[irm-diagnostics] " + "; ".join(formatted_layers)
