import math
from collections.abc import Sequence
from numbers import Real

from configuration.configuration_error import ConfigurationError


def validate_context_signals(
    values: Sequence[object],
    expected_dimension: int,
    location: str,
) -> tuple[float, ...]:
    if len(values) != expected_dimension:
        raise ConfigurationError(
            f"{location} must contain exactly {expected_dimension} values; "
            f"received {len(values)}"
        )
    if any(
        not isinstance(value, Real) or isinstance(value, bool)
        for value in values
    ):
        raise ConfigurationError(f"{location} must contain only numeric values")

    normalized_values = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in normalized_values):
        raise ConfigurationError(f"{location} must contain only finite values")
    if any(value < 0.0 or value > 1.0 for value in normalized_values):
        raise ConfigurationError(
            f"{location} values must be between 0 and 1 inclusive"
        )
    return normalized_values
