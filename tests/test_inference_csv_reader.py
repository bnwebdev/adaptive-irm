import tempfile
import unittest
from pathlib import Path

from configuration import ConfigurationError
from configuration import GenerationRequest
from inference import load_generation_requests_from_csv


class InferenceCsvReaderTest(unittest.TestCase):
    def test_adaptive_rows_load_in_file_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "requests.csv"
            dataset_path.write_text(
                "question,wildfires,floods\n"
                "First question,1,0\n"
                "Second question,0.25,0.75\n",
                encoding="utf-8",
            )

            requests = load_generation_requests_from_csv(
                dataset_path,
                ("wildfires", "floods"),
                2,
            )

        self.assertEqual(
            requests,
            (
                GenerationRequest("First question", (1.0, 0.0)),
                GenerationRequest("Second question", (0.25, 0.75)),
            ),
        )

    def test_zero_signal_dataset_requires_only_question(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "requests.csv"
            dataset_path.write_text(
                'question\n"Question, with comma"\n',
                encoding="utf-8",
            )

            requests = load_generation_requests_from_csv(
                dataset_path,
                (),
                0,
            )

        self.assertEqual(
            requests,
            (GenerationRequest("Question, with comma"),),
        )

    def test_exact_column_order_is_required(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "requests.csv"
            dataset_path.write_text(
                "question,floods,wildfires\nQuestion,0,1\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "columns must be.*question.*wildfires.*floods",
            ):
                load_generation_requests_from_csv(
                    dataset_path,
                    ("wildfires", "floods"),
                    2,
                )

    def test_empty_question_names_source_row(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "requests.csv"
            dataset_path.write_text(
                "question,wildfires\n ,1\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                r"row 2 'question' must be non-empty",
            ):
                load_generation_requests_from_csv(
                    dataset_path,
                    ("wildfires",),
                    1,
                )

    def test_invalid_signal_names_source_row(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "requests.csv"
            dataset_path.write_text(
                "question,wildfires\nQuestion,invalid\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ConfigurationError,
                r"row 2 signals must contain numeric values",
            ):
                load_generation_requests_from_csv(
                    dataset_path,
                    ("wildfires",),
                    1,
                )

    def test_missing_signal_value_names_source_row(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "requests.csv"
            dataset_path.write_text(
                "question,wildfires\nQuestion\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ConfigurationError,
                r"row 2 signals must contain numeric values",
            ):
                load_generation_requests_from_csv(
                    dataset_path,
                    ("wildfires",),
                    1,
                )

    def test_empty_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "requests.csv"
            dataset_path.write_text(
                "question,wildfires\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "must contain at least one row",
            ):
                load_generation_requests_from_csv(
                    dataset_path,
                    ("wildfires",),
                    1,
                )


if __name__ == "__main__":
    unittest.main()
