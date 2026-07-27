import os

import pandas as pd
import torch


class DataSet(torch.utils.data.Dataset):
    def __init__(
        self,
        path_to_data,
        padding_token_id,
        beginning_of_sequence_token_id,
        end_of_sequence_token_id,
        maximum_sequence_length,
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

        print(
            f"pad: {self.padding_token_id}\n"
            f"bos: {self.beginning_of_sequence_token_id}\n"
            f"eos: {self.end_of_sequence_token_id}"
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        dataframe_row = self.data.iloc[index, :]
        token_ids: list[int] = dataframe_row.iloc[1]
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

        return input_ids, labels

    def generate_mask(self, size, lengths):
        attention_mask = torch.ones((len(lengths), size))
        for sequence_index, sequence_length in enumerate(lengths):
            attention_mask[sequence_index, sequence_length:] = 0
        return attention_mask

    def pad_to_longest(self, batch):
        input_sequences, label_sequences = zip(*batch)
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

        return (
            torch.tensor(padded_input_ids),
            attention_mask,
            torch.tensor(padded_labels),
        )
