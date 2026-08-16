from pathlib import Path

from configuration import DataSpec
from multi_signal_crisis_dataset.build_crossed_artifacts import (
    build_crossed_artifacts,
)
from multi_signal_crisis_dataset.build_signal_conditions import (
    build_signal_conditions,
)
from multi_signal_crisis_dataset.load_comparison_questions import (
    load_comparison_questions,
)
from multi_signal_crisis_dataset.multi_signal_crisis_audit import (
    MultiSignalCrisisAudit,
)
from multi_signal_crisis_dataset.multi_signal_crisis_constants import (
    EXPECTED_SIGNAL_COLUMNS,
    QUESTIONS_PER_CRISIS,
)
from multi_signal_crisis_dataset.select_balanced_question_panel import (
    select_balanced_question_panel,
)
from multi_signal_crisis_dataset.validate_crossed_artifacts import (
    validate_crossed_artifacts,
)
from multi_signal_crisis_dataset.write_crossed_artifacts import (
    write_crossed_artifacts,
)


def prepare_multi_signal_crisis_dataset(
    data_spec: DataSpec,
    source_path: Path,
    input_path: Path,
    manifest_path: Path,
    seed: int = 42,
    force: bool = False,
) -> MultiSignalCrisisAudit:
    if data_spec.signal_columns != EXPECTED_SIGNAL_COLUMNS:
        raise ValueError(
            "Crisis signal columns must be ordered exactly as "
            f"{EXPECTED_SIGNAL_COLUMNS}; received {data_spec.signal_columns}"
        )
    source_questions = load_comparison_questions(
        source_path,
        data_spec.signal_columns,
    )
    panel = select_balanced_question_panel(
        source_questions,
        data_spec.signal_columns,
        QUESTIONS_PER_CRISIS,
        seed,
    )
    conditions = build_signal_conditions(data_spec.signal_columns)
    input_data, manifest_data = build_crossed_artifacts(
        panel,
        conditions,
        data_spec.signal_columns,
    )
    audit = validate_crossed_artifacts(
        panel,
        conditions,
        input_data,
        manifest_data,
        data_spec.signal_columns,
    )
    write_crossed_artifacts(
        input_data,
        manifest_data,
        input_path,
        manifest_path,
        force,
    )
    return audit
