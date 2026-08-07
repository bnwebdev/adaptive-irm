from pathlib import Path

import pandas as pd

from configuration import DataSpec
from crisis_comparison_dataset.build_crisis_comparison_rows import (
    build_crisis_comparison_rows,
)
from crisis_comparison_dataset.crisis_comparison_audit import (
    CrisisComparisonAudit,
)
from crisis_comparison_dataset.load_prepared_indices import (
    load_prepared_indices,
)
from crisis_comparison_dataset.write_crisis_comparison_rows import (
    write_crisis_comparison_rows,
)
from data_preparation import build_prepared_dataset_paths


def prepare_crisis_comparison_dataset(
    data_spec: DataSpec,
    original_tsv_path: Path,
    output_path: Path,
    force: bool = False,
) -> CrisisComparisonAudit:
    if not original_tsv_path.is_file():
        raise FileNotFoundError(f"Original TSV is missing: {original_tsv_path}")
    source_data = pd.read_csv(original_tsv_path, sep="\t")
    prepared_paths = build_prepared_dataset_paths(data_spec)
    training_indices = load_prepared_indices(
        prepared_paths.train,
        "train",
        len(source_data),
    )
    test_indices = load_prepared_indices(
        prepared_paths.test,
        "test",
        len(source_data),
    )
    output_data, audit = build_crisis_comparison_rows(
        source_data,
        training_indices,
        test_indices,
        data_spec.signal_columns,
    )
    write_crisis_comparison_rows(output_data, output_path, force)
    return audit
