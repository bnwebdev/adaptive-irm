import pandas as pd
from sklearn.model_selection import train_test_split

from data_preparation.data_constants import TEST_DATA_PROPORTION
from data_preparation.data_constants import TEST_SPLIT
from data_preparation.data_constants import TRAIN_SPLIT
from data_preparation.data_constants import (
    VALIDATION_DATA_PROPORTION,
)
from data_preparation.data_constants import VALIDATION_SPLIT


def split_dataset(
    source_data: pd.DataFrame,
    random_seed: int,
) -> dict[str, pd.DataFrame]:
    initial_train, test = train_test_split(
        source_data,
        test_size=TEST_DATA_PROPORTION,
        random_state=random_seed,
    )
    train, validation = train_test_split(
        initial_train,
        test_size=(
            VALIDATION_DATA_PROPORTION
            / (1 - TEST_DATA_PROPORTION)
        ),
        random_state=random_seed,
    )
    return {
        TRAIN_SPLIT: train,
        VALIDATION_SPLIT: validation,
        TEST_SPLIT: test,
    }
