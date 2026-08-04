from transformers import PreTrainedTokenizerBase

from configuration import DataSpec
from data_preparation.build_prepared_dataset_paths import (
    build_prepared_dataset_paths,
)
from data_preparation.data_constants import DATA_SPLIT_RANDOM_SEED
from data_preparation.load_source_dataset import (
    load_source_dataset,
)
from data_preparation.prepared_dataset_paths import (
    PreparedDatasetPaths,
)
from data_preparation.save_tokenized_split import (
    save_tokenized_split,
)
from data_preparation.split_dataset import split_dataset
from data_preparation.tokenize_dataframe import tokenize_dataframe


class DatasetPreparer:
    def prepare(
        self,
        data_spec: DataSpec,
        tokenizer: PreTrainedTokenizerBase,
        force: bool = False,
    ) -> PreparedDatasetPaths:
        prepared_paths = build_prepared_dataset_paths(data_spec)
        if prepared_paths.all_exist() and not force:
            return prepared_paths

        source_data = load_source_dataset(data_spec)
        split_data = split_dataset(
            source_data,
            random_seed=DATA_SPLIT_RANDOM_SEED,
            signal_stratification_enabled=(
                data_spec.signal_stratification.enabled
            ),
        )
        for split_name, split_frame in split_data.items():
            tokenized_frame = tokenize_dataframe(
                dataframe=split_frame,
                tokenizer=tokenizer,
                include_context_signals=bool(
                    data_spec.signal_columns
                ),
            )
            save_tokenized_split(
                dataframe=tokenized_frame,
                output_path=prepared_paths.for_split(split_name),
            )
        return prepared_paths
