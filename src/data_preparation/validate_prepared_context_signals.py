from configuration import ConfigurationError
from configuration import validate_context_signals


def validate_prepared_context_signals(
    values: object,
    expected_dimension: int,
    location: str,
) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)):
        raise ConfigurationError(
            f"{location} must contain a signal sequence"
        )
    return validate_context_signals(
        values,
        expected_dimension=expected_dimension,
        location=location,
    )
