import pandas as pd

from data_preparation.data_constants import (
    SIGNAL_VALUE_RANGE_BOUNDARIES,
)


def build_signal_stratification_matrix(
    context_signals: pd.Series,
) -> pd.DataFrame:
    row_features = []
    for signal_vector in context_signals:
        features = set()
        active_count = 0
        for signal_index, signal_value in enumerate(signal_vector):
            if signal_value == 0.0:
                features.add(f"signal_{signal_index}:inactive")
                continue

            active_count += 1
            features.add(f"signal_{signal_index}:active")
            if signal_value <= SIGNAL_VALUE_RANGE_BOUNDARIES[0]:
                value_range = "low"
            elif signal_value <= SIGNAL_VALUE_RANGE_BOUNDARIES[1]:
                value_range = "medium"
            else:
                value_range = "high"
            features.add(
                f"signal_{signal_index}:range_{value_range}"
            )

        if active_count == 0:
            features.add("active_count:none")
        elif active_count == 1:
            features.add("active_count:one")
        else:
            features.add("active_count:multiple")
        row_features.append(features)

    feature_names = sorted(set().union(*row_features))
    return pd.DataFrame(
        [
            [feature_name in features for feature_name in feature_names]
            for features in row_features
        ],
        columns=feature_names,
        dtype=bool,
    )
