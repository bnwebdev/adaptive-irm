from typing import Any

import pandas as pd

from crisis_comparison_dataset.crisis_comparison_audit import (
    CrisisComparisonAudit,
)
from crisis_comparison_dataset.crisis_comparison_constants import (
    CRISIS_TYPE_COLUMN,
    EXPECTED_CRISIS_SIGNAL_COLUMNS,
    GENERATED_QUESTION_COLUMN,
    REQUIRED_ORIGINAL_TSV_COLUMNS,
)
from crisis_comparison_dataset.normalize_crisis_question import (
    normalize_crisis_question,
)
from inference.comparison_csv_constants import QUESTION_COLUMN


def build_crisis_comparison_rows(
    source_data: pd.DataFrame,
    training_indices: list[int],
    test_indices: list[int],
    signal_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, CrisisComparisonAudit]:
    missing_columns = [
        column_name
        for column_name in REQUIRED_ORIGINAL_TSV_COLUMNS
        if column_name not in source_data.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Original TSV is missing required columns: {missing_columns}"
        )
    if signal_columns != EXPECTED_CRISIS_SIGNAL_COLUMNS:
        raise ValueError(
            "Crisis signal columns must be ordered exactly as "
            f"{EXPECTED_CRISIS_SIGNAL_COLUMNS}; received {signal_columns}"
        )

    overlapping_indices = set(training_indices) & set(test_indices)
    if overlapping_indices:
        raise ValueError(
            "Prepared train and test datasets overlap at source indices "
            f"{sorted(overlapping_indices)[:10]}"
        )

    training_questions: set[str] = set()
    for source_index in training_indices:
        question = source_data.iloc[source_index][GENERATED_QUESTION_COLUMN]
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Training source index {source_index} has an empty "
                f"'{GENERATED_QUESTION_COLUMN}' value"
            )
        training_questions.add(normalize_crisis_question(question))

    output_rows: list[dict[str, Any]] = []
    seen_test_questions: set[str] = set()
    removed_training_overlap_count = 0
    removed_test_duplicate_count = 0
    final_category_counts = {
        signal_name: 0 for signal_name in signal_columns
    }

    for source_index in test_indices:
        source_row = source_data.iloc[source_index]
        question = source_row[GENERATED_QUESTION_COLUMN]
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Test source index {source_index} has an empty "
                f"'{GENERATED_QUESTION_COLUMN}' value"
            )
        crisis_type = source_row[CRISIS_TYPE_COLUMN]
        if not isinstance(crisis_type, str) or crisis_type not in signal_columns:
            raise ValueError(
                f"Test source index {source_index} has unknown crisis type "
                f"{crisis_type!r}; expected one of {signal_columns}"
            )

        normalized_question = normalize_crisis_question(question)
        if normalized_question in training_questions:
            removed_training_overlap_count += 1
            continue
        if normalized_question in seen_test_questions:
            removed_test_duplicate_count += 1
            continue

        output_row: dict[str, Any] = {QUESTION_COLUMN: question}
        output_row.update(
            {
                signal_name: float(signal_name == crisis_type)
                for signal_name in signal_columns
            }
        )
        output_rows.append(output_row)
        seen_test_questions.add(normalized_question)
        final_category_counts[crisis_type] += 1

    if not output_rows:
        raise ValueError(
            "No held-out test questions remain after training-overlap removal "
            "and test deduplication"
        )

    output_columns = [QUESTION_COLUMN, *signal_columns]
    output_data = pd.DataFrame(output_rows, columns=output_columns)
    audit = CrisisComparisonAudit(
        training_row_count=len(training_indices),
        test_row_count=len(test_indices),
        unique_training_question_count=len(training_questions),
        removed_training_overlap_count=removed_training_overlap_count,
        removed_test_duplicate_count=removed_test_duplicate_count,
        final_row_count=len(output_data),
        final_category_counts=final_category_counts,
    )
    return output_data, audit
