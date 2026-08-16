from dataclasses import dataclass


@dataclass(frozen=True)
class MultiSignalCrisisAudit:
    question_count: int
    question_counts_by_source: dict[str, int]
    condition_count: int
    condition_counts_by_active_signal_count: dict[int, int]
    row_count: int
