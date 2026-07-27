from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from configuration import DataSpec
from data_preparation import build_tokenized_dataset_path
from data_preparation.data_constants import TEST_SPLIT
from data_preparation.data_constants import TRAIN_SPLIT
from data_preparation.data_constants import VALIDATION_SPLIT
from lightning.data_set import DataSet


class DataModule(LightningDataModule):
    def __init__(
        self,
        data_spec: DataSpec,
        tokenizer: PreTrainedTokenizerBase,
        maximum_sequence_length: int,
    ):
        super().__init__()
        self.train_path = build_tokenized_dataset_path(
            data_spec,
            TRAIN_SPLIT,
        )
        self.validation_path = build_tokenized_dataset_path(
            data_spec,
            VALIDATION_SPLIT,
        )
        self.test_path = build_tokenized_dataset_path(
            data_spec,
            TEST_SPLIT,
        )
        self.tokenizer = tokenizer
        self.batch_size = data_spec.batch_size
        self.maximum_sequence_length = maximum_sequence_length
        self.number_of_workers = data_spec.num_workers
        self.pad_token_id = tokenizer.pad_token_id
        self.beginning_of_sequence_token_id = tokenizer.bos_token_id
        self.end_of_sequence_token_id = tokenizer.eos_token_id

        if self.pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id")
        if self.end_of_sequence_token_id is None:
            raise ValueError("Tokenizer must define eos_token_id")

    def setup(self, stage: str | None = None):
        if stage == "fit" or stage is None:
            self.train_dataset = DataSet(
                self.train_path,
                padding_token_id=self.pad_token_id,
                beginning_of_sequence_token_id=(
                    self.beginning_of_sequence_token_id
                ),
                end_of_sequence_token_id=(
                    self.end_of_sequence_token_id
                ),
                maximum_sequence_length=(
                    self.maximum_sequence_length
                ),
            )
            self.val_dataset = DataSet(
                self.validation_path,
                padding_token_id=self.pad_token_id,
                beginning_of_sequence_token_id=(
                    self.beginning_of_sequence_token_id
                ),
                end_of_sequence_token_id=(
                    self.end_of_sequence_token_id
                ),
                maximum_sequence_length=(
                    self.maximum_sequence_length
                ),
            )
        elif stage == "test":
            self.test_dataset = DataSet(
                self.test_path,
                padding_token_id=self.pad_token_id,
                beginning_of_sequence_token_id=(
                    self.beginning_of_sequence_token_id
                ),
                end_of_sequence_token_id=(
                    self.end_of_sequence_token_id
                ),
                maximum_sequence_length=(
                    self.maximum_sequence_length
                ),
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.train_dataset.pad_to_longest,
            num_workers=self.number_of_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.val_dataset.pad_to_longest,
            num_workers=self.number_of_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.test_dataset.pad_to_longest,
            num_workers=self.number_of_workers,
            pin_memory=True,
        )
