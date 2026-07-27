from dataclasses import dataclass
from pathlib import Path

from data_preparation.data_constants import TEST_SPLIT
from data_preparation.data_constants import TRAIN_SPLIT
from data_preparation.data_constants import VALIDATION_SPLIT


@dataclass(frozen=True)
class PreparedDatasetPaths:
    train: Path
    validation: Path
    test: Path

    def all_exist(self) -> bool:
        return all(path.exists() for path in self.as_tuple())

    def as_tuple(self) -> tuple[Path, Path, Path]:
        return (self.train, self.validation, self.test)

    def for_split(self, split_name: str) -> Path:
        paths_by_split = {
            TRAIN_SPLIT: self.train,
            VALIDATION_SPLIT: self.validation,
            TEST_SPLIT: self.test,
        }
        try:
            return paths_by_split[split_name]
        except KeyError as error:
            raise ValueError(
                f"Unsupported prepared dataset split '{split_name}'"
            ) from error
