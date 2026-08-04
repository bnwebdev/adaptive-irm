import pandas as pd

from configuration import DataSpec
from data_preparation.data_constants import SOURCE_TEXT_COLUMN
from data_preparation.normalize_source_context_signals import (
    normalize_source_context_signals,
)


def load_source_dataset(
    data_spec: DataSpec,
) -> pd.DataFrame:
    source_path = (
        data_spec.directory / f"{data_spec.name}.csv"
    )
    source_columns = [
        SOURCE_TEXT_COLUMN,
        *data_spec.signal_columns,
    ]
    source_data = pd.read_csv(
        source_path,
        dtype=str,
        na_filter=False,
        usecols=source_columns,
    )
    if not data_spec.signal_columns:
        return source_data
    return normalize_source_context_signals(
        source_data,
        data_spec.signal_columns,
    )
