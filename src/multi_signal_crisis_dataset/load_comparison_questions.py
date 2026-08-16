from pathlib import Path

import pandas as pd

from configuration import validate_context_signals
from crisis_comparison_dataset import normalize_crisis_question
from multi_signal_crisis_dataset.multi_signal_crisis_constants import (
    QUESTION_COLUMN,
)
from multi_signal_crisis_dataset.panel_question import PanelQuestion


def load_comparison_questions(
    source_path: Path,
    signal_columns: tuple[str, ...],
) -> tuple[PanelQuestion, ...]:
    if not source_path.is_file():
        raise FileNotFoundError(f"Comparison input is missing: {source_path}")

    source_data = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    expected_columns = [QUESTION_COLUMN, *signal_columns]
    if source_data.columns.tolist() != expected_columns:
        raise ValueError(
            "Comparison input columns must be ordered exactly as "
            f"{expected_columns}; received {source_data.columns.tolist()}"
        )
    if source_data.empty:
        raise ValueError("Comparison input must contain at least one row")

    normalized_questions: set[str] = set()
    questions: list[PanelQuestion] = []
    for row_position, row in source_data.iterrows():
        question = row[QUESTION_COLUMN]
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Comparison input row {row_position + 2} has an empty question"
            )
        normalized_question = normalize_crisis_question(question)
        if normalized_question in normalized_questions:
            raise ValueError(
                "Comparison input contains a duplicate normalized question at "
                f"row {row_position + 2}: {question!r}"
            )
        normalized_questions.add(normalized_question)

        raw_values = [row[signal_column] for signal_column in signal_columns]
        try:
            numeric_values = [float(value) for value in raw_values]
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Comparison input row "
                f"{row_position + 2} contains a non-numeric signal"
            ) from error
        signal_values = validate_context_signals(
            numeric_values,
            len(signal_columns),
            f"comparison input row {row_position + 2} signals",
        )
        if any(value not in (0.0, 1.0) for value in signal_values):
            raise ValueError(
                f"Comparison input row {row_position + 2} must be binary"
            )
        if sum(signal_values) != 1.0:
            raise ValueError(
                f"Comparison input row {row_position + 2} must be one-hot"
            )
        source_crisis = signal_columns[signal_values.index(1.0)]
        questions.append(
            PanelQuestion(
                identifier="",
                text=question,
                source_crisis=source_crisis,
            )
        )
    return tuple(questions)
