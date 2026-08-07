from configuration.configuration_error import ConfigurationError
from configuration.experiment_config import ExperimentConfig


def validate_experiment_configuration(configuration: ExperimentConfig) -> None:
    data = configuration.data
    inference = configuration.inference
    irm = configuration.irm

    if irm is None:
        if data is not None and data.signal_columns:
            raise ConfigurationError("data.signal_columns requires an irm section")
        if data is not None and data.signal_stratification.enabled:
            raise ConfigurationError(
                "data.signal_stratification.enabled requires an irm section"
            )
        if inference is not None and inference.requests:
            raise ConfigurationError("inference.requests requires an irm section")
        return

    signal_dimension = irm.signal_dimension
    if data is not None:
        if len(data.signal_columns) != signal_dimension:
            raise ConfigurationError(
                "data.signal_columns must contain exactly "
                f"irm.signal_dimension ({signal_dimension}) names; "
                f"received {len(data.signal_columns)}"
            )
        if data.signal_stratification.enabled and signal_dimension == 0:
            raise ConfigurationError(
                "data.signal_stratification.enabled requires a positive "
                "irm.signal_dimension and configured data.signal_columns"
            )

    if inference is None:
        return
    if (
        signal_dimension > 0
        and inference.dataset_path is not None
        and data is None
    ):
        raise ConfigurationError(
            "inference.dataset_path with a positive irm.signal_dimension "
            "requires data.signal_columns"
        )
    if signal_dimension > 0 and inference.prompts:
        raise ConfigurationError(
            "inference.prompts is valid only when irm.signal_dimension is 0; "
            "use inference.requests for adaptive inference"
        )
    for request_index, request in enumerate(inference.requests):
        if len(request.context_signals) != signal_dimension:
            raise ConfigurationError(
                f"inference.requests[{request_index}].signals must contain exactly "
                f"{signal_dimension} values; received "
                f"{len(request.context_signals)}"
            )
