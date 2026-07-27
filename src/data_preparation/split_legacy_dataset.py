import pandas as pd
from sklearn.model_selection import train_test_split

from configuration import DataSpec
from data_preparation.data_constants import SPLIT_DIRECTORY_NAME


def split_legacy_dataset(data_spec: DataSpec) -> None:
    source_path = (
        data_spec.directory / f"{data_spec.name}.csv"
    )
    all_data: pd.DataFrame = pd.read_csv(
        source_path,
        dtype=str,
        na_filter=False,
    )[["text"]]
    all_data["Index"] = list(range(len(all_data)))
    all_data["Fake_Label"] = list(range(len(all_data)))
    all_data = all_data[["Index", "text", "Fake_Label"]]

    initial_train, test, initial_train_labels, _ = (
        train_test_split(
            all_data[["text"]],
            all_data["Fake_Label"],
            test_size=0.05,
            random_state=42,
        )
    )
    train, validation, _, _ = (
        train_test_split(
            initial_train[["text"]],
            initial_train_labels,
            test_size=0.05 / 0.95,
            random_state=42,
        )
    )

    split_directory = (
        data_spec.directory / SPLIT_DIRECTORY_NAME
    )
    split_directory.mkdir(parents=True, exist_ok=True)

    train.to_csv(
        split_directory / f"{data_spec.name}_train.csv"
    )
    test.to_csv(
        split_directory / f"{data_spec.name}_test.csv"
    )
    validation.to_csv(
        split_directory / f"{data_spec.name}_val.csv"
    )
