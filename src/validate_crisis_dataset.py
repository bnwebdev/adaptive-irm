import argparse
import math
from pathlib import Path

import pandas as pd

from configuration import load_experiment_config
from data_preparation.build_prepared_dataset_paths import (
    build_prepared_dataset_paths,
)
from data_preparation.data_constants import CONTEXT_SIGNALS_COLUMN
from data_preparation.data_constants import PREPARED_INDEX_COLUMN
from data_preparation.data_constants import SOURCE_TEXT_COLUMN
from data_preparation.data_constants import TEST_DATA_PROPORTION
from data_preparation.data_constants import TEST_SPLIT
from data_preparation.data_constants import TOKENIZED_DATA_COLUMN
from data_preparation.data_constants import TRAIN_SPLIT
from data_preparation.data_constants import VALIDATION_DATA_PROPORTION
from data_preparation.data_constants import VALIDATION_SPLIT
from data_preparation.load_source_dataset import load_source_dataset
from data_preparation.split_dataset import split_dataset
from data_preparation.validate_prepared_context_signals import (
    validate_prepared_context_signals,
)


DEFAULT_CONFIGURATION_PATH = Path(
    "configs/gpt2_crisis_5_signals_all_layers.yaml"
)
EXPECTED_CRISIS_SIGNAL_COLUMNS = (
    "wildfires",
    "cyclones",
    "earthquakes",
    "hurricanes",
    "floods",
)
EXPECTED_SOURCE_ROW_COUNT = 41_152


def main() -> None:
    argument_parser = argparse.ArgumentParser(
        description=(
            "Validate the five-signal crisis source CSV and its prepared "
            "train, validation, and test datasets."
        )
    )
    argument_parser.add_argument(
        "configuration",
        nargs="?",
        type=Path,
        default=DEFAULT_CONFIGURATION_PATH,
    )
    argument_parser.add_argument(
        "--source-only",
        action="store_true",
        help=(
            "Validate the configuration and source CSV without requiring "
            "prepared pickle files."
        ),
    )
    arguments = argument_parser.parse_args()

    configuration = load_experiment_config(arguments.configuration)
    if configuration.data is None:
        raise ValueError("Crisis dataset validation requires a data section")
    if configuration.irm is None:
        raise ValueError("Crisis dataset validation requires an IRM section")
    if configuration.data.signal_columns != EXPECTED_CRISIS_SIGNAL_COLUMNS:
        raise ValueError(
            "Expected crisis signal columns in enum order "
            f"{EXPECTED_CRISIS_SIGNAL_COLUMNS}; received "
            f"{configuration.data.signal_columns}"
        )
    if configuration.irm.signal_dimension != len(
        EXPECTED_CRISIS_SIGNAL_COLUMNS
    ):
        raise ValueError(
            "Expected IRM signal dimension "
            f"{len(EXPECTED_CRISIS_SIGNAL_COLUMNS)}; received "
            f"{configuration.irm.signal_dimension}"
        )
    if not configuration.data.signal_stratification.enabled:
        raise ValueError("Crisis signal stratification must be enabled")

    source_data = load_source_dataset(configuration.data)
    if len(source_data) != EXPECTED_SOURCE_ROW_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SOURCE_ROW_COUNT} source rows; received "
            f"{len(source_data)}"
        )
    empty_text_rows = source_data.index[
        source_data[SOURCE_TEXT_COLUMN].str.strip() == ""
    ].tolist()
    if empty_text_rows:
        raise ValueError(
            f"Source text is empty at rows: {empty_text_rows[:10]}"
        )

    signal_counts = {
        signal_name: 0
        for signal_name in EXPECTED_CRISIS_SIGNAL_COLUMNS
    }
    for source_index, context_signals in source_data[
        CONTEXT_SIGNALS_COLUMN
    ].items():
        normalized_signals = validate_prepared_context_signals(
            context_signals,
            expected_dimension=configuration.irm.signal_dimension,
            location=f"source row {source_index} context signals",
        )
        if any(signal not in (0.0, 1.0) for signal in normalized_signals):
            raise ValueError(
                f"Source row {source_index} must contain binary signals; "
                f"received {normalized_signals}"
            )
        if sum(normalized_signals) != 1.0:
            raise ValueError(
                f"Source row {source_index} must contain exactly one active "
                f"signal; received {normalized_signals}"
            )
        active_signal_index = normalized_signals.index(1.0)
        active_signal_name = EXPECTED_CRISIS_SIGNAL_COLUMNS[
            active_signal_index
        ]
        signal_counts[active_signal_name] += 1

    minimum_stratified_group_size = math.ceil(
        1.0 / min(TEST_DATA_PROPORTION, VALIDATION_DATA_PROPORTION)
    )
    undersized_signals = {
        signal_name: signal_count
        for signal_name, signal_count in signal_counts.items()
        if signal_count < minimum_stratified_group_size
    }
    if undersized_signals:
        raise ValueError(
            "Signals do not meet the minimum stratification group size "
            f"{minimum_stratified_group_size}: {undersized_signals}"
        )

    print(f"configuration: {arguments.configuration}")
    print(f"source rows: {len(source_data)}")
    print(f"signal order: {configuration.data.signal_columns}")
    print(f"source signal counts: {signal_counts}")

    if arguments.source_only:
        print("source validation: PASSED")
        return

    expected_splits = split_dataset(
        source_data,
        random_seed=configuration.runtime.seed,
        signal_stratification_enabled=True,
    )
    prepared_paths = build_prepared_dataset_paths(configuration.data)
    prepared_paths_by_split = {
        TRAIN_SPLIT: prepared_paths.train,
        VALIDATION_SPLIT: prepared_paths.validation,
        TEST_SPLIT: prepared_paths.test,
    }
    expected_columns = [
        PREPARED_INDEX_COLUMN,
        TOKENIZED_DATA_COLUMN,
        CONTEXT_SIGNALS_COLUMN,
    ]
    all_prepared_indices: set[int] = set()

    for split_name in (TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT):
        prepared_path = prepared_paths_by_split[split_name]
        if not prepared_path.is_file():
            raise FileNotFoundError(
                f"Prepared {split_name} dataset is missing: {prepared_path}"
            )
        prepared_data = pd.read_pickle(prepared_path)
        if prepared_data.columns.tolist() != expected_columns:
            raise ValueError(
                f"Prepared {split_name} columns must be {expected_columns}; "
                f"received {prepared_data.columns.tolist()}"
            )

        expected_indices = set(expected_splits[split_name].index.tolist())
        prepared_indices = set(
            prepared_data[PREPARED_INDEX_COLUMN].tolist()
        )
        if len(prepared_indices) != len(prepared_data):
            raise ValueError(
                f"Prepared {split_name} dataset contains duplicate indices"
            )
        if prepared_indices != expected_indices:
            missing_indices = sorted(expected_indices - prepared_indices)
            unexpected_indices = sorted(prepared_indices - expected_indices)
            raise ValueError(
                f"Prepared {split_name} membership differs from the "
                "deterministic signal-aware split; missing "
                f"{missing_indices[:10]}, unexpected "
                f"{unexpected_indices[:10]}"
            )
        overlapping_indices = all_prepared_indices & prepared_indices
        if overlapping_indices:
            raise ValueError(
                f"Prepared {split_name} overlaps an earlier split at indices "
                f"{sorted(overlapping_indices)[:10]}"
            )
        all_prepared_indices.update(prepared_indices)

        split_signal_counts = {
            signal_name: 0
            for signal_name in EXPECTED_CRISIS_SIGNAL_COLUMNS
        }
        for prepared_row_number, prepared_row in prepared_data.iterrows():
            source_index = prepared_row[PREPARED_INDEX_COLUMN]
            tokenized_data = prepared_row[TOKENIZED_DATA_COLUMN]
            if not isinstance(tokenized_data, list) or not tokenized_data:
                raise ValueError(
                    f"Prepared {split_name} row {prepared_row_number} must "
                    "contain a non-empty token list"
                )
            if any(
                not isinstance(token_identifier, int)
                for token_identifier in tokenized_data
            ):
                raise ValueError(
                    f"Prepared {split_name} row {prepared_row_number} contains "
                    "a non-integer token identifier"
                )

            prepared_signals = validate_prepared_context_signals(
                prepared_row[CONTEXT_SIGNALS_COLUMN],
                expected_dimension=configuration.irm.signal_dimension,
                location=(
                    f"prepared {split_name} source index {source_index} "
                    "context signals"
                ),
            )
            source_signals = source_data.at[
                source_index,
                CONTEXT_SIGNALS_COLUMN,
            ]
            if prepared_signals != source_signals:
                raise ValueError(
                    f"Prepared {split_name} source index {source_index} has "
                    f"signals {prepared_signals}; expected {source_signals}"
                )
            active_signal_name = EXPECTED_CRISIS_SIGNAL_COLUMNS[
                prepared_signals.index(1.0)
            ]
            split_signal_counts[active_signal_name] += 1

        print(
            f"{split_name}: {len(prepared_data)} rows, "
            f"signal counts {split_signal_counts}, path {prepared_path}"
        )

    expected_source_indices = set(source_data.index.tolist())
    if all_prepared_indices != expected_source_indices:
        raise ValueError(
            "Prepared split union does not cover the source dataset exactly"
        )

    print("prepared dataset validation: PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"crisis dataset validation: FAILED: {error}") from error
