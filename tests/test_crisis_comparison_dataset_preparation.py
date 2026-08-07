import tempfile
import unittest
from pathlib import Path

import pandas as pd

from configuration import DataSpec
from crisis_comparison_dataset import (
    normalize_crisis_question,
    prepare_crisis_comparison_dataset,
)
from crisis_comparison_dataset.build_crisis_comparison_rows import (
    build_crisis_comparison_rows,
)
from crisis_comparison_dataset.crisis_comparison_constants import (
    EXPECTED_CRISIS_SIGNAL_COLUMNS,
)
from crisis_comparison_dataset.load_prepared_indices import (
    load_prepared_indices,
)


class CrisisComparisonDatasetPreparationTests(unittest.TestCase):
    def test_normalization_collapses_whitespace_and_uses_unicode_casefold(self):
        self.assertEqual(
            normalize_crisis_question("  Wie   heißt\tDIE Straße?  "),
            "wie heisst die strasse?",
        )

    def test_preparation_uses_saved_order_and_removes_overlap_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            source_path = root_path / "original.tsv"
            output_path = root_path / "comparison.csv"
            data_spec = self._write_fixture(
                root_path,
                source_path,
                training_indices=[0, 6],
                test_indices=[5, 3, 4, 2],
            )

            audit = prepare_crisis_comparison_dataset(
                data_spec,
                source_path,
                output_path,
            )

            output_data = pd.read_csv(output_path)
            self.assertEqual(
                output_data.columns.tolist(),
                ["question", *EXPECTED_CRISIS_SIGNAL_COLUMNS],
            )
            self.assertEqual(
                output_data["question"].tolist(),
                ["Where is help needed?", "What happened?"],
            )
            self.assertEqual(
                output_data[list(EXPECTED_CRISIS_SIGNAL_COLUMNS)].values.tolist(),
                [
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0],
                ],
            )
            self.assertEqual(audit.training_row_count, 2)
            self.assertEqual(audit.test_row_count, 4)
            self.assertEqual(audit.unique_training_question_count, 2)
            self.assertEqual(audit.removed_training_overlap_count, 1)
            self.assertEqual(audit.removed_test_duplicate_count, 1)
            self.assertEqual(audit.final_row_count, 2)
            self.assertEqual(
                audit.final_category_counts,
                {
                    "wildfires": 0,
                    "cyclones": 1,
                    "earthquakes": 0,
                    "hurricanes": 0,
                    "floods": 1,
                },
            )

    def test_existing_output_is_preserved_without_force(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root_path = Path(temporary_directory)
            source_path = root_path / "original.tsv"
            output_path = root_path / "comparison.csv"
            data_spec = self._write_fixture(
                root_path,
                source_path,
                training_indices=[0],
                test_indices=[3],
            )
            output_path.write_text("existing\n", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "Pass --force"):
                prepare_crisis_comparison_dataset(
                    data_spec,
                    source_path,
                    output_path,
                )

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "existing\n",
            )
            prepare_crisis_comparison_dataset(
                data_spec,
                source_path,
                output_path,
                force=True,
            )
            self.assertEqual(
                pd.read_csv(output_path)["question"].tolist(),
                ["What happened?"],
            )

    def test_index_loader_rejects_invalid_saved_indices(self):
        invalid_values = (
            ([0, 0], "duplicate"),
            ([0.5], "non-integer"),
            ([3], "outside.*range"),
            ([-1], "outside.*range"),
        )
        for values, expected_message in invalid_values:
            with self.subTest(values=values):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    prepared_path = Path(temporary_directory) / "split.pkl"
                    pd.DataFrame({"Index": values}).to_pickle(prepared_path)
                    with self.assertRaisesRegex(
                        ValueError,
                        expected_message,
                    ):
                        load_prepared_indices(prepared_path, "test", 3)

    def test_builder_rejects_train_test_index_overlap(self):
        source_data = self._source_data()
        with self.assertRaisesRegex(ValueError, "train and test.*overlap"):
            build_crisis_comparison_rows(
                source_data,
                [0],
                [0, 3],
                EXPECTED_CRISIS_SIGNAL_COLUMNS,
            )

    def test_builder_rejects_reordered_signal_columns(self):
        source_data = self._source_data()
        with self.assertRaisesRegex(ValueError, "ordered exactly"):
            build_crisis_comparison_rows(
                source_data,
                [0],
                [3],
                tuple(reversed(EXPECTED_CRISIS_SIGNAL_COLUMNS)),
            )

    def test_builder_rejects_invalid_test_source_values(self):
        invalid_values = (
            ("generated_question", " ", "empty"),
            ("crisis_type", "storm", "unknown crisis type"),
        )
        for column_name, invalid_value, expected_message in invalid_values:
            with self.subTest(column_name=column_name):
                source_data = self._source_data()
                source_data.at[3, column_name] = invalid_value
                with self.assertRaisesRegex(ValueError, expected_message):
                    build_crisis_comparison_rows(
                        source_data,
                        [0],
                        [3],
                        EXPECTED_CRISIS_SIGNAL_COLUMNS,
                    )

    def test_builder_rejects_an_empty_final_dataset(self):
        source_data = self._source_data()
        with self.assertRaisesRegex(ValueError, "No held-out test questions"):
            build_crisis_comparison_rows(
                source_data,
                [0],
                [2],
                EXPECTED_CRISIS_SIGNAL_COLUMNS,
            )

    def _write_fixture(
        self,
        root_path: Path,
        source_path: Path,
        training_indices: list[int],
        test_indices: list[int],
    ) -> DataSpec:
        data_spec = DataSpec(
            directory=root_path,
            name="dataset",
            signal_columns=EXPECTED_CRISIS_SIGNAL_COLUMNS,
        )
        self._source_data().to_csv(source_path, sep="\t", index=False)
        tokenized_directory = root_path / "tokenized"
        tokenized_directory.mkdir()
        pd.DataFrame({"Index": training_indices}).to_pickle(
            tokenized_directory / "dataset_train.pkl"
        )
        pd.DataFrame({"Index": test_indices}).to_pickle(
            tokenized_directory / "dataset_test.pkl"
        )
        return data_spec

    def _source_data(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "tweet_id": list(range(7)),
                "generated_question": [
                    "How can people help?",
                    "Unused row",
                    "  HOW can   people HELP? ",
                    "What happened?",
                    " what HAPPENED? ",
                    "Where is help needed?",
                    "Who responded?",
                ],
                "tweet_text": ["tweet"] * 7,
                "crisis_type": [
                    "wildfires",
                    "hurricanes",
                    "earthquakes",
                    "cyclones",
                    "earthquakes",
                    "floods",
                    "hurricanes",
                ],
            }
        )


if __name__ == "__main__":
    unittest.main()
