import pandas as pd

from configuration import DataSpec


def load_source_dataset(
    data_spec: DataSpec,
) -> pd.DataFrame:
    source_path = (
        data_spec.directory / f"{data_spec.name}.csv"
    )
    return pd.read_csv(
        source_path,
        dtype=str,
        na_filter=False,
        usecols=["text"],
    )
