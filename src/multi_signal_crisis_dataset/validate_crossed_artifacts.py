from collections import Counter

import pandas as pd

from multi_signal_crisis_dataset.multi_signal_crisis_audit import (
    MultiSignalCrisisAudit,
)
from multi_signal_crisis_dataset.multi_signal_crisis_constants import (
    ACTIVE_SIGNAL_COUNT_COLUMN,
    ACTIVE_SIGNALS_COLUMN,
    CONDITION_FAMILY_COLUMN,
    CONDITION_ID_COLUMN,
    EXPECTED_CONDITION_COUNT,
    EXPECTED_QUESTION_COUNT,
    EXPECTED_ROW_COUNT,
    INCLUDES_SOURCE_CRISIS_COLUMN,
    QUESTION_COLUMN,
    QUESTION_ID_COLUMN,
    QUESTIONS_PER_CRISIS,
    SOURCE_CRISIS_COLUMN,
)
from multi_signal_crisis_dataset.panel_question import PanelQuestion
from multi_signal_crisis_dataset.signal_condition import SignalCondition


def validate_crossed_artifacts(
    panel: tuple[PanelQuestion, ...],
    conditions: tuple[SignalCondition, ...],
    input_data: pd.DataFrame,
    manifest_data: pd.DataFrame,
    signal_columns: tuple[str, ...],
) -> MultiSignalCrisisAudit:
    if len(panel) != EXPECTED_QUESTION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUESTION_COUNT} panel questions; received "
            f"{len(panel)}"
        )
    source_counts = Counter(question.source_crisis for question in panel)
    expected_source_counts = {
        signal_name: QUESTIONS_PER_CRISIS for signal_name in signal_columns
    }
    if dict(source_counts) != expected_source_counts:
        raise ValueError(
            f"Panel source counts must be {expected_source_counts}; received "
            f"{dict(source_counts)}"
        )
    if len({question.text for question in panel}) != len(panel):
        raise ValueError("Panel questions must be unique")
    if len({question.identifier for question in panel}) != len(panel):
        raise ValueError("Panel question identifiers must be unique")

    if len(conditions) != EXPECTED_CONDITION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CONDITION_COUNT} conditions; received "
            f"{len(conditions)}"
        )
    condition_vectors = [condition.signal_values for condition in conditions]
    if len({condition.identifier for condition in conditions}) != len(conditions):
        raise ValueError("Signal condition identifiers must be unique")
    if len(set(condition_vectors)) != len(condition_vectors):
        raise ValueError("Signal conditions must not contain duplicate vectors")
    expected_vectors = {
        tuple(float((mask >> position) & 1) for position in range(len(signal_columns)))
        for mask in range(2 ** len(signal_columns))
    }
    if set(condition_vectors) != expected_vectors:
        raise ValueError("Signal conditions must contain the complete binary space")
    active_count_counts = Counter(
        len(condition.active_signals) for condition in conditions
    )
    if dict(active_count_counts) != {0: 1, 1: 5, 2: 10, 3: 10, 4: 5, 5: 1}:
        raise ValueError(
            "Condition counts by active signals are invalid: "
            f"{dict(active_count_counts)}"
        )

    if (
        len(input_data) != EXPECTED_ROW_COUNT
        or len(manifest_data) != EXPECTED_ROW_COUNT
    ):
        raise ValueError(
            f"Input and manifest must each contain {EXPECTED_ROW_COUNT} rows"
        )
    join_columns = [QUESTION_COLUMN, *signal_columns]
    if not input_data[join_columns].equals(manifest_data[join_columns]):
        raise ValueError("Input and manifest join columns must match in exact order")
    if input_data.duplicated(subset=join_columns).any():
        raise ValueError("Input question-and-signal join keys must be unique")
    manifest_identity_columns = [QUESTION_ID_COLUMN, CONDITION_ID_COLUMN]
    if manifest_data.duplicated(subset=manifest_identity_columns).any():
        raise ValueError("Manifest question-and-condition identifiers must be unique")
    rows_per_question = manifest_data.groupby(QUESTION_ID_COLUMN).size()
    if not (rows_per_question == EXPECTED_CONDITION_COUNT).all():
        raise ValueError("Every question must occur once under every condition")
    rows_per_condition = manifest_data.groupby(CONDITION_ID_COLUMN).size()
    if not (rows_per_condition == EXPECTED_QUESTION_COUNT).all():
        raise ValueError("Every condition must contain every panel question")

    for condition_position, condition in enumerate(conditions):
        block_start = condition_position * len(panel)
        block_end = block_start + len(panel)
        manifest_block = manifest_data.iloc[block_start:block_end]
        if manifest_block[CONDITION_ID_COLUMN].tolist() != [
            condition.identifier
        ] * len(panel):
            raise ValueError("Manifest condition ordering is invalid")
        if manifest_block[QUESTION_ID_COLUMN].tolist() != [
            question.identifier for question in panel
        ]:
            raise ValueError("Manifest question ordering is invalid")
        if manifest_block[SOURCE_CRISIS_COLUMN].tolist() != [
            question.source_crisis for question in panel
        ]:
            raise ValueError("Manifest source-crisis metadata is invalid")
        if manifest_block[CONDITION_FAMILY_COLUMN].tolist() != [
            condition.family
        ] * len(panel):
            raise ValueError("Manifest condition-family metadata is invalid")
        if manifest_block[ACTIVE_SIGNAL_COUNT_COLUMN].tolist() != [
            len(condition.active_signals)
        ] * len(panel):
            raise ValueError("Manifest active-signal counts are invalid")
        if manifest_block[ACTIVE_SIGNALS_COLUMN].tolist() != [
            "|".join(condition.active_signals)
        ] * len(panel):
            raise ValueError("Manifest active-signal names are invalid")
        expected_source_inclusion = [
            question.source_crisis in condition.active_signals
            for question in panel
        ]
        if (
            manifest_block[INCLUDES_SOURCE_CRISIS_COLUMN].tolist()
            != expected_source_inclusion
        ):
            raise ValueError("Manifest source-inclusion metadata is invalid")

    return MultiSignalCrisisAudit(
        question_count=len(panel),
        question_counts_by_source=dict(source_counts),
        condition_count=len(conditions),
        condition_counts_by_active_signal_count=dict(active_count_counts),
        row_count=len(input_data),
    )
