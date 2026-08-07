import csv
from pathlib import Path

from configuration import ConfigurationError
from configuration import GenerationRequest
from configuration import validate_context_signals
from inference.comparison_csv_constants import QUESTION_COLUMN


def load_generation_requests_from_csv(
    dataset_path: Path,
    signal_columns: tuple[str, ...],
    signal_dimension: int,
) -> tuple[GenerationRequest, ...]:
    if len(signal_columns) != signal_dimension:
        raise ValueError(
            "Inference dataset signal columns must contain exactly "
            f"{signal_dimension} names; received {len(signal_columns)}"
        )
    expected_columns = (QUESTION_COLUMN, *signal_columns)
    try:
        dataset_file = dataset_path.open(
            "r",
            encoding="utf-8",
            newline="",
        )
    except OSError as error:
        raise ValueError(
            f"Cannot read inference dataset {dataset_path}: {error}"
        ) from error

    with dataset_file:
        reader = csv.DictReader(dataset_file)
        actual_columns = tuple(reader.fieldnames or ())
        if len(actual_columns) != len(set(actual_columns)):
            raise ValueError(
                f"Inference dataset {dataset_path} contains duplicate columns"
            )
        if actual_columns != expected_columns:
            raise ValueError(
                f"Inference dataset {dataset_path} columns must be "
                f"{expected_columns}; received {actual_columns}"
            )

        requests = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    f"Inference dataset {dataset_path} row {row_number} "
                    "contains more values than its header"
                )
            question = row[QUESTION_COLUMN]
            if question is None or not question.strip():
                raise ValueError(
                    f"Inference dataset {dataset_path} row {row_number} "
                    f"'{QUESTION_COLUMN}' must be non-empty"
                )
            try:
                raw_signals = tuple(
                    float(row[signal_column])
                    for signal_column in signal_columns
                )
            except (TypeError, ValueError) as error:
                raise ConfigurationError(
                    f"Inference dataset {dataset_path} row {row_number} "
                    "signals must contain numeric values"
                ) from error
            context_signals = validate_context_signals(
                raw_signals,
                expected_dimension=signal_dimension,
                location=(
                    f"Inference dataset {dataset_path} row {row_number} signals"
                ),
            )
            requests.append(
                GenerationRequest(
                    prompt=question,
                    context_signals=context_signals,
                )
            )

    if not requests:
        raise ValueError(
            f"Inference dataset {dataset_path} must contain at least one row"
        )
    return tuple(requests)
