from transformers import PreTrainedTokenizerBase

from configuration import DataSpec
from data_preparation import build_tokenized_dataset_path
from data_preparation.data_constants import SPLIT_DIRECTORY_NAME
from data_preparation.data_constants import TEST_SPLIT
from data_preparation.data_constants import TRAIN_SPLIT
from data_preparation.data_constants import VALIDATION_SPLIT
from data_preparation.split_legacy_dataset import (
    split_legacy_dataset,
)
from data_preparation.tokenize_legacy_split_dataframe import (
    tokenize_legacy_split_dataframe,
)


def temporarily_prepare_legacy_data_when_missing(
    data_spec: DataSpec,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    output_paths = {
        split_name: build_tokenized_dataset_path(
            data_spec,
            split_name,
        )
        for split_name in (
            TRAIN_SPLIT,
            VALIDATION_SPLIT,
            TEST_SPLIT,
        )
    }
    if all(output_path.exists() for output_path in output_paths.values()):
        return

    split_legacy_dataset(data_spec)
    split_directory = (
        data_spec.directory / SPLIT_DIRECTORY_NAME
    )
    source_paths = {
        TRAIN_SPLIT: (
            split_directory / f"{data_spec.name}_train.csv"
        ),
        VALIDATION_SPLIT: (
            split_directory / f"{data_spec.name}_test.csv"
        ),
        TEST_SPLIT: (
            split_directory / f"{data_spec.name}_val.csv"
        ),
    }

    for split_name, source_path in source_paths.items():
        tokenized_dataframe = tokenize_legacy_split_dataframe(
            source_path,
            tokenizer,
        )
        output_path = output_paths[split_name]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tokenized_dataframe.to_pickle(output_path)
