import math

import pandas as pd

from data_preparation.assign_multilabel_split_positions import (
    assign_multilabel_split_positions,
)
from data_preparation.build_signal_stratification_matrix import (
    build_signal_stratification_matrix,
)
from data_preparation.data_constants import CONTEXT_SIGNALS_COLUMN
from data_preparation.data_constants import TEST_DATA_PROPORTION
from data_preparation.data_constants import TEST_SPLIT
from data_preparation.data_constants import TRAIN_SPLIT
from data_preparation.data_constants import (
    VALIDATION_DATA_PROPORTION,
)
from data_preparation.data_constants import VALIDATION_SPLIT


def split_signal_stratified_dataset(
    source_data: pd.DataFrame,
    random_seed: int,
) -> dict[str, pd.DataFrame]:
    number_of_rows = len(source_data)
    minimum_dataset_size = math.ceil(
        1.0
        / min(TEST_DATA_PROPORTION, VALIDATION_DATA_PROPORTION)
    )
    if number_of_rows < minimum_dataset_size:
        raise ValueError(
            "Signal-aware splitting requires at least "
            f"{minimum_dataset_size} rows; received {number_of_rows}"
        )

    stratification_matrix = build_signal_stratification_matrix(
        source_data[CONTEXT_SIGNALS_COLUMN]
    )
    feature_counts = stratification_matrix.sum(axis=0)
    rare_features = feature_counts[
        feature_counts < minimum_dataset_size
    ]
    if not rare_features.empty:
        rare_feature_summary = ", ".join(
            f"{feature_name} ({int(feature_count)} rows)"
            for feature_name, feature_count in rare_features.items()
        )
        raise ValueError(
            "Signal-aware splitting cannot preserve derived groups that "
            f"occur fewer than {minimum_dataset_size} times: "
            f"{rare_feature_summary}"
        )

    test_size = math.ceil(
        number_of_rows * TEST_DATA_PROPORTION
    )
    initial_train_size = number_of_rows - test_size
    validation_size = math.ceil(
        initial_train_size
        * VALIDATION_DATA_PROPORTION
        / (1.0 - TEST_DATA_PROPORTION)
    )
    train_size = initial_train_size - validation_size
    train_positions, validation_positions, test_positions = (
        assign_multilabel_split_positions(
            stratification_matrix.to_numpy(),
            (train_size, validation_size, test_size),
            random_seed,
        )
    )
    return {
        TRAIN_SPLIT: source_data.iloc[train_positions],
        VALIDATION_SPLIT: source_data.iloc[validation_positions],
        TEST_SPLIT: source_data.iloc[test_positions],
    }
