import os

import pandas as pd
import torch

from data_preparation.data_constants import CONTEXT_SIGNALS_COLUMN
from data_preparation.data_constants import PREPARED_INDEX_COLUMN
from data_preparation.data_constants import TOKENIZED_DATA_COLUMN
from data_preparation.validate_prepared_context_signals import (
    validate_prepared_context_signals,
)


class DataSet(torch.utils.data.Dataset):
    def __init__(
        self,
        path_to_data,
        padding_token_id,
        beginning_of_sequence_token_id,
        end_of_sequence_token_id,
        maximum_sequence_length,
        signal_dimension=0,
    ):
        assert os.path.isfile(path_to_data), path_to_data
        self.data: pd.DataFrame = pd.read_pickle(path_to_data)

        self.padding_token_id = padding_token_id
        self.beginning_of_sequence_token_id = (
            beginning_of_sequence_token_id
        )
        self.end_of_sequence_token_id = (
            end_of_sequence_token_id
        )
        self.maximum_sequence_length = maximum_sequence_length
        self.signal_dimension = signal_dimension

        if signal_dimension > 0 and CONTEXT_SIGNALS_COLUMN not in self.data:
            raise ValueError(
                "Adaptive prepared dataset must contain "
                f"'{CONTEXT_SIGNALS_COLUMN}'"
            )
        if signal_dimension == 0 and CONTEXT_SIGNALS_COLUMN in self.data:
            for row_position, context_signals in enumerate(
                self.data[CONTEXT_SIGNALS_COLUMN]
            ):
                source_index = self.data.iloc[row_position][
                    PREPARED_INDEX_COLUMN
                ]
                validate_prepared_context_signals(
                    context_signals,
                    expected_dimension=0,
                    location=(
                        f"prepared row {source_index} "
                        f"'{CONTEXT_SIGNALS_COLUMN}'"
                    ),
                )

        print(
            f"pad: {self.padding_token_id}\n"
            f"bos: {self.beginning_of_sequence_token_id}\n"
            f"eos: {self.end_of_sequence_token_id}"
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        dataframe_row = self.data.iloc[index, :]
        token_ids: list[int] = dataframe_row[TOKENIZED_DATA_COLUMN]
        if len(token_ids) <= self.maximum_sequence_length:
            sequence_length = len(token_ids)
            token_ids = token_ids[:] + [
                self.end_of_sequence_token_id
            ]
            input_ids = token_ids[:sequence_length]
            labels = token_ids[1 : sequence_length + 1]
        else:
            input_ids = token_ids[: self.maximum_sequence_length]
            labels = token_ids[
                1 : self.maximum_sequence_length + 1
            ]

        if self.signal_dimension == 0:
            return input_ids, labels

        source_index = dataframe_row[PREPARED_INDEX_COLUMN]
        context_signals = validate_prepared_context_signals(
            dataframe_row[CONTEXT_SIGNALS_COLUMN],
            expected_dimension=self.signal_dimension,
            location=(
                f"prepared row {source_index} "
                f"'{CONTEXT_SIGNALS_COLUMN}'"
            ),
        )
        return input_ids, labels, context_signals

    def generate_mask(self, size, lengths):
        attention_mask = torch.ones((len(lengths), size))
        for sequence_index, sequence_length in enumerate(lengths):
            attention_mask[sequence_index, sequence_length:] = 0
        return attention_mask

    def pad_to_longest(self, batch):
        if self.signal_dimension == 0:
            input_sequences, label_sequences = zip(*batch)
            context_signals = None
        else:
            (
                input_sequences,
                label_sequences,
                context_signals,
            ) = zip(*batch)
        input_lengths = [
            len(input_sequence)
            for input_sequence in input_sequences
        ]
        padding_length = self.maximum_sequence_length
        attention_mask = self.generate_mask(
            padding_length,
            input_lengths,
        )

        padded_input_ids = [
            input_sequence
            + [self.padding_token_id]
            * (padding_length - len(input_sequence))
            for input_sequence in input_sequences
        ]
        padded_labels = [
            label_sequence
            + [self.padding_token_id]
            * (padding_length - len(label_sequence))
            for label_sequence in label_sequences
        ]

        collated_batch = (
            torch.tensor(padded_input_ids),
            attention_mask,
            torch.tensor(padded_labels),
        )
        if context_signals is None:
            return collated_batch
        return (
            *collated_batch,
            torch.tensor(context_signals, dtype=torch.float32),
        )
