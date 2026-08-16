from itertools import combinations

from multi_signal_crisis_dataset.multi_signal_crisis_constants import (
    CONDITION_FAMILIES,
)
from multi_signal_crisis_dataset.signal_condition import SignalCondition


def build_signal_conditions(
    signal_columns: tuple[str, ...],
) -> tuple[SignalCondition, ...]:
    conditions: list[SignalCondition] = []
    for active_count, family in enumerate(CONDITION_FAMILIES):
        for active_signals in combinations(signal_columns, active_count):
            conditions.append(
                SignalCondition(
                    identifier=f"condition_{len(conditions):02d}",
                    family=family,
                    active_signals=active_signals,
                    signal_values=tuple(
                        1.0 if signal_name in active_signals else 0.0
                        for signal_name in signal_columns
                    ),
                )
            )
    return tuple(conditions)
