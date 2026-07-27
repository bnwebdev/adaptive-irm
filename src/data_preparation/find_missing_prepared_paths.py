from pathlib import Path

from configuration import DataSpec
from data_preparation.build_prepared_dataset_paths import (
    build_prepared_dataset_paths,
)


def find_missing_prepared_paths(
    data_spec: DataSpec,
) -> tuple[Path, ...]:
    return tuple(
        path
        for path in build_prepared_dataset_paths(
            data_spec
        ).as_tuple()
        if not path.exists()
    )
