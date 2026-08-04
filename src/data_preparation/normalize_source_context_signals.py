import pandas as pd

from configuration import ConfigurationError
from configuration import validate_context_signals
from data_preparation.data_constants import CONTEXT_SIGNALS_COLUMN
from data_preparation.data_constants import SOURCE_TEXT_COLUMN


def normalize_source_context_signals(
    dataframe: pd.DataFrame,
    signal_columns: tuple[str, ...],
) -> pd.DataFrame:
    normalized_context_signals = []
    for row_index, row in dataframe.iterrows():
        normalized_row = []
        for signal_column in signal_columns:
            location = (
                f"source row {row_index} signal column "
                f"'{signal_column}'"
            )
            raw_value = row[signal_column]
            try:
                numeric_value = pd.to_numeric(
                    raw_value,
                    errors="raise",
                )
            except (TypeError, ValueError) as error:
                raise ConfigurationError(
                    f"{location} must contain only numeric values"
                ) from error

            normalized_value = validate_context_signals(
                (numeric_value,),
                expected_dimension=1,
                location=location,
            )[0]
            normalized_row.append(normalized_value)
        normalized_context_signals.append(tuple(normalized_row))

    normalized_dataframe = dataframe[[SOURCE_TEXT_COLUMN]].copy()
    normalized_dataframe[CONTEXT_SIGNALS_COLUMN] = (
        normalized_context_signals
    )
    return normalized_dataframe
