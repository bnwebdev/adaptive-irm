import pandas as pd

from multi_signal_crisis_dataset.multi_signal_crisis_constants import (
    ACTIVE_SIGNAL_COUNT_COLUMN,
    ACTIVE_SIGNALS_COLUMN,
    CONDITION_FAMILY_COLUMN,
    CONDITION_ID_COLUMN,
    INCLUDES_SOURCE_CRISIS_COLUMN,
    QUESTION_COLUMN,
    QUESTION_ID_COLUMN,
    SOURCE_CRISIS_COLUMN,
)
from multi_signal_crisis_dataset.panel_question import PanelQuestion
from multi_signal_crisis_dataset.signal_condition import SignalCondition


def build_crossed_artifacts(
    panel: tuple[PanelQuestion, ...],
    conditions: tuple[SignalCondition, ...],
    signal_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    input_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    for condition in conditions:
        signal_mapping = dict(zip(signal_columns, condition.signal_values))
        for question in panel:
            input_rows.append(
                {
                    QUESTION_COLUMN: question.text,
                    **signal_mapping,
                }
            )
            manifest_rows.append(
                {
                    QUESTION_ID_COLUMN: question.identifier,
                    CONDITION_ID_COLUMN: condition.identifier,
                    QUESTION_COLUMN: question.text,
                    SOURCE_CRISIS_COLUMN: question.source_crisis,
                    CONDITION_FAMILY_COLUMN: condition.family,
                    ACTIVE_SIGNAL_COUNT_COLUMN: len(condition.active_signals),
                    ACTIVE_SIGNALS_COLUMN: "|".join(condition.active_signals),
                    INCLUDES_SOURCE_CRISIS_COLUMN: (
                        question.source_crisis in condition.active_signals
                    ),
                    **signal_mapping,
                }
            )

    input_columns = [QUESTION_COLUMN, *signal_columns]
    manifest_columns = [
        QUESTION_ID_COLUMN,
        CONDITION_ID_COLUMN,
        QUESTION_COLUMN,
        SOURCE_CRISIS_COLUMN,
        CONDITION_FAMILY_COLUMN,
        ACTIVE_SIGNAL_COUNT_COLUMN,
        ACTIVE_SIGNALS_COLUMN,
        INCLUDES_SOURCE_CRISIS_COLUMN,
        *signal_columns,
    ]
    return (
        pd.DataFrame(input_rows, columns=input_columns),
        pd.DataFrame(manifest_rows, columns=manifest_columns),
    )
