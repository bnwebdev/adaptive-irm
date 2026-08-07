from numbers import Integral
from pathlib import Path

import pandas as pd

from data_preparation.data_constants import PREPARED_INDEX_COLUMN


def load_prepared_indices(
    prepared_path: Path,
    split_name: str,
    source_row_count: int,
) -> list[int]:
    if not prepared_path.is_file():
        raise FileNotFoundError(
            f"Prepared {split_name} dataset is missing: {prepared_path}"
        )

    prepared_data = pd.read_pickle(prepared_path)
    if PREPARED_INDEX_COLUMN not in prepared_data.columns:
        raise ValueError(
            f"Prepared {split_name} dataset must contain the "
            f"'{PREPARED_INDEX_COLUMN}' column"
        )

    indices: list[int] = []
    for prepared_row_number, source_index in enumerate(
        prepared_data[PREPARED_INDEX_COLUMN].tolist(),
        start=1,
    ):
        if isinstance(source_index, bool) or not isinstance(
            source_index,
            Integral,
        ):
            raise ValueError(
                f"Prepared {split_name} row {prepared_row_number} has "
                f"non-integer source index {source_index!r}"
            )
        normalized_index = int(source_index)
        if normalized_index < 0 or normalized_index >= source_row_count:
            raise ValueError(
                f"Prepared {split_name} row {prepared_row_number} has "
                f"source index {normalized_index} outside the original TSV "
                f"range [0, {source_row_count})"
            )
        indices.append(normalized_index)

    if len(set(indices)) != len(indices):
        raise ValueError(
            f"Prepared {split_name} dataset contains duplicate source indices"
        )
    return indices
