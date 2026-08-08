import csv
from collections.abc import Sequence
from pathlib import Path

from configuration import GenerationRequest
from inference.comparison_csv_constants import BASE_RESPONSE_COLUMN
from inference.comparison_csv_constants import IRM_RESPONSE_COLUMN
from inference.comparison_csv_constants import QUESTION_COLUMN
from inference.comparison_result import ComparisonResult
from inference.normalize_comparison_response import normalize_comparison_response


def write_comparison_results_csv(
    output_path: Path,
    comparisons: Sequence[ComparisonResult],
    requests: Sequence[GenerationRequest],
    signal_columns: tuple[str, ...],
) -> None:
    if len(comparisons) != len(requests):
        raise ValueError(
            "Comparison output requires one result for every inference request; "
            f"received {len(comparisons)} results and {len(requests)} requests"
        )

    rows = []
    for row_number, (comparison, request) in enumerate(
        zip(comparisons, requests),
        start=1,
    ):
        if comparison.prompt != request.prompt:
            raise ValueError(
                f"Comparison result {row_number} prompt does not match "
                "its inference request"
            )
        if len(request.context_signals) != len(signal_columns):
            raise ValueError(
                f"Comparison request {row_number} contains "
                f"{len(request.context_signals)} signals for "
                f"{len(signal_columns)} signal columns"
            )
        row = {
            QUESTION_COLUMN: request.prompt,
            BASE_RESPONSE_COLUMN: normalize_comparison_response(
                comparison.base_result.generated_text
            ),
            IRM_RESPONSE_COLUMN: normalize_comparison_response(
                comparison.irm_result.generated_text
            ),
        }
        row.update(zip(signal_columns, request.context_signals))
        rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        fieldnames = (
            QUESTION_COLUMN,
            BASE_RESPONSE_COLUMN,
            IRM_RESPONSE_COLUMN,
            *signal_columns,
        )
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
