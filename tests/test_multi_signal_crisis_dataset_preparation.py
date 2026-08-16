import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from configuration import DataSpec
from multi_signal_crisis_dataset import (
    build_signal_conditions,
    prepare_multi_signal_crisis_dataset,
)
from multi_signal_crisis_dataset.load_comparison_questions import (
    load_comparison_questions,
)
from multi_signal_crisis_dataset.multi_signal_crisis_constants import (
    EXPECTED_SIGNAL_COLUMNS,
)
from multi_signal_crisis_dataset.select_balanced_question_panel import (
    select_balanced_question_panel,
)
from multi_signal_crisis_dataset.write_crossed_artifacts import (
    write_crossed_artifacts,
)


class MultiSignalCrisisDatasetPreparationTests(unittest.TestCase):
    def test_conditions_cover_complete_binary_space_in_cardinality_order(self):
        conditions = build_signal_conditions(EXPECTED_SIGNAL_COLUMNS)

        self.assertEqual(len(conditions), 32)
        self.assertEqual(
            [len(condition.active_signals) for condition in conditions],
            [0] + [1] * 5 + [2] * 10 + [3] * 10 + [4] * 5 + [5],
        )
        self.assertEqual(
            conditions[6].active_signals,
            ("wildfires", "cyclones"),
        )
        self.assertEqual(
            conditions[-1].signal_values,
            (1.0, 1.0, 1.0, 1.0, 1.0),
        )
        self.assertEqual(
            len({condition.signal_values for condition in conditions}),
            32,
        )

    def test_preparation_builds_balanced_crossed_artifacts_and_exact_join(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            source_path = root_path / "comparison.csv"
            input_path = root_path / "edge_input.csv"
            manifest_path = root_path / "edge_manifest.csv"
            self._write_valid_source(source_path, rows_per_crisis=21)

            audit = prepare_multi_signal_crisis_dataset(
                self._data_spec(root_path),
                source_path,
                input_path,
                manifest_path,
            )

            input_data = pd.read_csv(input_path)
            manifest_data = pd.read_csv(manifest_path)
            join_columns = ["question", *EXPECTED_SIGNAL_COLUMNS]
            self.assertEqual(len(input_data), 3200)
            self.assertEqual(len(manifest_data), 3200)
            self.assertTrue(
                input_data[join_columns].equals(manifest_data[join_columns])
            )
            self.assertFalse(input_data.duplicated(join_columns).any())
            self.assertEqual(manifest_data["question_id"].nunique(), 100)
            self.assertEqual(manifest_data["condition_id"].nunique(), 32)
            self.assertTrue(
                (manifest_data.groupby("question_id").size() == 32).all()
            )
            self.assertTrue(
                (manifest_data.groupby("condition_id").size() == 100).all()
            )
            self.assertEqual(
                manifest_data.drop_duplicates("question_id")[
                    "source_crisis"
                ].value_counts().to_dict(),
                {signal_name: 20 for signal_name in EXPECTED_SIGNAL_COLUMNS},
            )
            self.assertEqual(
                manifest_data.drop_duplicates("condition_id")[
                    "active_signal_count"
                ].value_counts().sort_index().to_dict(),
                {0: 1, 1: 5, 2: 10, 3: 10, 4: 5, 5: 1},
            )
            first_question_rows = manifest_data[
                manifest_data["question_id"] == "question_001"
            ]
            vectors = {
                tuple(row)
                for row in first_question_rows[
                    list(EXPECTED_SIGNAL_COLUMNS)
                ].to_numpy()
            }
            self.assertEqual(len(vectors), 32)
            self.assertEqual(audit.question_count, 100)
            self.assertEqual(audit.condition_count, 32)
            self.assertEqual(audit.row_count, 3200)

    def test_balanced_selection_is_deterministic_and_seeded(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source_path = Path(temporary_directory) / "comparison.csv"
            self._write_valid_source(source_path, rows_per_crisis=21)
            questions = load_comparison_questions(
                source_path,
                EXPECTED_SIGNAL_COLUMNS,
            )

            first_panel = select_balanced_question_panel(
                questions,
                EXPECTED_SIGNAL_COLUMNS,
                20,
                42,
            )
            repeated_panel = select_balanced_question_panel(
                questions,
                EXPECTED_SIGNAL_COLUMNS,
                20,
                42,
            )
            alternate_panel = select_balanced_question_panel(
                questions,
                EXPECTED_SIGNAL_COLUMNS,
                20,
                7,
            )

            self.assertEqual(first_panel, repeated_panel)
            self.assertNotEqual(first_panel, alternate_panel)
            self.assertEqual(
                [question.identifier for question in first_panel],
                [f"question_{position:03d}" for position in range(1, 101)],
            )

    def test_source_validation_rejects_invalid_rows_before_outputs(self):
        invalid_cases = (
            ("blank", "question", 0, " ", "empty question"),
            ("non_numeric", "wildfires", 0, "bad", "non-numeric signal"),
            ("non_binary", "wildfires", 0, 0.5, "must be binary"),
            ("non_one_hot", "cyclones", 0, 1.0, "must be one-hot"),
        )
        for case_name, column_name, row_position, value, message in invalid_cases:
            with self.subTest(case_name=case_name):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    root_path = Path(temporary_directory)
                    source_path = root_path / "comparison.csv"
                    input_path = root_path / "input.csv"
                    manifest_path = root_path / "manifest.csv"
                    source_data = self._valid_source_data(20)
                    source_data[column_name] = source_data[column_name].astype(
                        object
                    )
                    source_data.at[row_position, column_name] = value
                    source_data.to_csv(source_path, index=False)

                    with self.assertRaisesRegex(ValueError, message):
                        prepare_multi_signal_crisis_dataset(
                            self._data_spec(root_path),
                            source_path,
                            input_path,
                            manifest_path,
                        )

                    self.assertFalse(input_path.exists())
                    self.assertFalse(manifest_path.exists())

    def test_source_validation_rejects_duplicate_and_reordered_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            source_path = root_path / "comparison.csv"
            source_data = self._valid_source_data(20)
            source_data.at[1, "question"] = source_data.at[0, "question"].upper()
            source_data.to_csv(source_path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate normalized"):
                load_comparison_questions(source_path, EXPECTED_SIGNAL_COLUMNS)

            reordered_path = root_path / "reordered.csv"
            reordered_columns = [
                "question",
                *tuple(reversed(EXPECTED_SIGNAL_COLUMNS)),
            ]
            self._valid_source_data(20)[reordered_columns].to_csv(
                reordered_path,
                index=False,
            )
            with self.assertRaisesRegex(ValueError, "ordered exactly"):
                load_comparison_questions(
                    reordered_path,
                    EXPECTED_SIGNAL_COLUMNS,
                )

    def test_preparation_fails_when_a_crisis_has_fewer_than_twenty_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            source_path = root_path / "comparison.csv"
            source_data = self._valid_source_data(20)
            flood_rows = source_data["floods"] == 1.0
            source_data = source_data.drop(source_data[flood_rows].index[-1])
            source_data.to_csv(source_path, index=False)

            with self.assertRaisesRegex(
                ValueError,
                "'floods' has 19 candidates",
            ):
                prepare_multi_signal_crisis_dataset(
                    self._data_spec(root_path),
                    source_path,
                    root_path / "input.csv",
                    root_path / "manifest.csv",
                )

    def test_existing_output_pair_is_preserved_without_force(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            source_path = root_path / "comparison.csv"
            input_path = root_path / "input.csv"
            manifest_path = root_path / "manifest.csv"
            self._write_valid_source(source_path, rows_per_crisis=20)
            input_path.write_text("existing input\n", encoding="utf-8")
            manifest_path.write_text("existing manifest\n", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "Pass --force"):
                prepare_multi_signal_crisis_dataset(
                    self._data_spec(root_path),
                    source_path,
                    input_path,
                    manifest_path,
                )

            self.assertEqual(
                input_path.read_text(encoding="utf-8"),
                "existing input\n",
            )
            self.assertEqual(
                manifest_path.read_text(encoding="utf-8"),
                "existing manifest\n",
            )
            prepare_multi_signal_crisis_dataset(
                self._data_spec(root_path),
                source_path,
                input_path,
                manifest_path,
                force=True,
            )
            self.assertEqual(len(pd.read_csv(input_path)), 3200)
            self.assertEqual(len(pd.read_csv(manifest_path)), 3200)

    def test_configuration_rejects_unknown_signal_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            with self.assertRaisesRegex(ValueError, "ordered exactly"):
                prepare_multi_signal_crisis_dataset(
                    DataSpec(
                        directory=root_path,
                        name="dataset",
                        signal_columns=tuple(reversed(EXPECTED_SIGNAL_COLUMNS)),
                    ),
                    root_path / "missing.csv",
                    root_path / "input.csv",
                    root_path / "manifest.csv",
                )

    def test_pair_write_rolls_back_both_outputs_when_installation_fails(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            input_path = root_path / "input.csv"
            manifest_path = root_path / "manifest.csv"
            input_path.write_text("old input\n", encoding="utf-8")
            manifest_path.write_text("old manifest\n", encoding="utf-8")
            original_replace = os.replace
            replacement_count = 0

            def fail_during_second_installation(
                source_path: Path,
                destination_path: Path,
            ) -> None:
                nonlocal replacement_count
                replacement_count += 1
                if replacement_count == 4:
                    raise OSError("simulated installation failure")
                original_replace(source_path, destination_path)

            with patch(
                "multi_signal_crisis_dataset.write_crossed_artifacts.os.replace",
                side_effect=fail_during_second_installation,
            ):
                with self.assertRaisesRegex(
                    OSError,
                    "simulated installation failure",
                ):
                    write_crossed_artifacts(
                        pd.DataFrame({"value": [1]}),
                        pd.DataFrame({"value": [2]}),
                        input_path,
                        manifest_path,
                        force=True,
                    )

            self.assertEqual(
                input_path.read_text(encoding="utf-8"),
                "old input\n",
            )
            self.assertEqual(
                manifest_path.read_text(encoding="utf-8"),
                "old manifest\n",
            )

    def _data_spec(self, root_path: Path) -> DataSpec:
        return DataSpec(
            directory=root_path,
            name="dataset",
            signal_columns=EXPECTED_SIGNAL_COLUMNS,
        )

    def _write_valid_source(
        self,
        source_path: Path,
        rows_per_crisis: int,
    ) -> None:
        self._valid_source_data(rows_per_crisis).to_csv(source_path, index=False)

    def _valid_source_data(self, rows_per_crisis: int) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for signal_name in EXPECTED_SIGNAL_COLUMNS:
            for question_number in range(rows_per_crisis):
                row: dict[str, object] = {
                    "question": f"{signal_name} question {question_number}",
                }
                row.update(
                    {
                        candidate_signal: float(candidate_signal == signal_name)
                        for candidate_signal in EXPECTED_SIGNAL_COLUMNS
                    }
                )
                rows.append(row)
        return pd.DataFrame(rows, columns=["question", *EXPECTED_SIGNAL_COLUMNS])


if __name__ == "__main__":
    unittest.main()
