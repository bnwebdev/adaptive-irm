from dataclasses import dataclass


@dataclass(frozen=True)
class CrisisComparisonAudit:
    training_row_count: int
    test_row_count: int
    unique_training_question_count: int
    removed_training_overlap_count: int
    removed_test_duplicate_count: int
    final_row_count: int
    final_category_counts: dict[str, int]
