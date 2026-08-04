import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from unittest.mock import patch

import pandas as pd

import tokenize_data
from configuration import ConfigurationError
from configuration import DataSpec
from configuration import ModelSpec
from configuration import SignalStratificationSpec
from data_preparation import build_prepared_dataset_paths
from data_preparation import DatasetPreparer
from data_preparation import MissingPreparedDatasetError
from data_preparation import prepare_data
from data_preparation import validate_prepared_data
from data_preparation.build_signal_stratification_matrix import (
    build_signal_stratification_matrix,
)
from data_preparation.data_constants import CONTEXT_SIGNALS_COLUMN
from utils.parse_data_preparation_arguments import (
    parse_data_preparation_arguments,
)


class FakeTokenizer:
    def __init__(self):
        self.call_count = 0

    def __call__(
        self,
        text,
        *,
        add_special_tokens,
        padding,
    ):
        self.call_count += 1
        return {"input_ids": [len(text)]}


class DataPreparationTest(unittest.TestCase):
    def test_prepared_paths_use_validation_and_test_suffixes(self):
        data_spec = DataSpec(
            directory=Path("datasets/example"),
            name="example",
        )

        prepared_paths = build_prepared_dataset_paths(data_spec)

        self.assertEqual(
            prepared_paths.train,
            Path("datasets/example/tokenized/example_train.pkl"),
        )
        self.assertEqual(
            prepared_paths.validation,
            Path("datasets/example/tokenized/example_val.pkl"),
        )
        self.assertEqual(
            prepared_paths.test,
            Path("datasets/example/tokenized/example_test.pkl"),
        )

    def test_preparer_creates_90_5_5_splits(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="example",
            )
            pd.DataFrame(
                {"text": [f"row {index}" for index in range(100)]}
            ).to_csv(
                data_spec.directory / "example.csv",
                index=False,
            )
            tokenizer = FakeTokenizer()

            prepared_paths = DatasetPreparer().prepare(
                data_spec,
                tokenizer,
            )

            self.assertEqual(
                len(pd.read_pickle(prepared_paths.train)),
                90,
            )
            self.assertEqual(
                len(pd.read_pickle(prepared_paths.validation)),
                5,
            )
            self.assertEqual(
                len(pd.read_pickle(prepared_paths.test)),
                5,
            )
            self.assertEqual(tokenizer.call_count, 100)
            validation_indexes = set(
                pd.read_pickle(prepared_paths.validation)["Index"]
            )
            test_indexes = set(
                pd.read_pickle(prepared_paths.test)["Index"]
            )
            self.assertEqual(
                validation_indexes,
                {32, 39, 48, 94, 96},
            )
            self.assertEqual(
                test_indexes,
                {44, 45, 53, 70, 83},
            )

    def test_zero_signal_preparation_preserves_exact_columns(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="example",
            )
            pd.DataFrame(
                {
                    "text": [f"row {index}" for index in range(100)],
                    "ignored": range(100),
                }
            ).to_csv(
                data_spec.directory / "example.csv",
                index=False,
            )

            prepared_paths = DatasetPreparer().prepare(
                data_spec,
                FakeTokenizer(),
            )

            for prepared_path in prepared_paths.as_tuple():
                self.assertEqual(
                    list(pd.read_pickle(prepared_path).columns),
                    ["Index", "Tokenized_Data"],
                )

    def test_adaptive_preparation_preserves_configured_signal_order(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="adaptive",
                signal_columns=("severity_b", "severity_a"),
            )
            source_data = pd.DataFrame(
                {
                    "text": [f"row {index}" for index in range(100)],
                    "severity_a": [index / 100 for index in range(100)],
                    "severity_b": [
                        (100 - index) / 100 for index in range(100)
                    ],
                    "ignored": range(100),
                }
            )
            source_data.to_csv(
                data_spec.directory / "adaptive.csv",
                index=False,
            )

            prepared_paths = DatasetPreparer().prepare(
                data_spec,
                FakeTokenizer(),
            )

            prepared_frames = [
                pd.read_pickle(prepared_path)
                for prepared_path in prepared_paths.as_tuple()
            ]
            for prepared_frame in prepared_frames:
                self.assertEqual(
                    list(prepared_frame.columns),
                    ["Index", "Tokenized_Data", "Context_Signals"],
                )
                for _, prepared_row in prepared_frame.iterrows():
                    source_index = prepared_row["Index"]
                    self.assertEqual(
                        prepared_row["Context_Signals"],
                        (
                            float(source_data.loc[source_index, "severity_b"]),
                            float(source_data.loc[source_index, "severity_a"]),
                        ),
                    )
                    self.assertTrue(
                        all(
                            isinstance(value, float)
                            for value in prepared_row["Context_Signals"]
                        )
                    )

            self.assertEqual(
                set().union(
                    *(
                        set(frame["Index"])
                        for frame in prepared_frames
                    )
                ),
                set(range(100)),
            )

    def test_disabled_signal_stratification_preserves_seeded_split(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="adaptive",
                signal_columns=("severity",),
            )
            pd.DataFrame(
                {
                    "text": [f"row {index}" for index in range(100)],
                    "severity": [index / 100 for index in range(100)],
                }
            ).to_csv(
                data_spec.directory / "adaptive.csv",
                index=False,
            )

            prepared_paths = DatasetPreparer().prepare(
                data_spec,
                FakeTokenizer(),
            )

            self.assertEqual(
                set(pd.read_pickle(prepared_paths.validation)["Index"]),
                {32, 39, 48, 94, 96},
            )
            self.assertEqual(
                set(pd.read_pickle(prepared_paths.test)["Index"]),
                {44, 45, 53, 70, 83},
            )

    def test_enabled_signal_stratification_preserves_derived_marginals(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="adaptive",
                signal_columns=("flood", "wildfire", "hurricane"),
                signal_stratification=SignalStratificationSpec(
                    enabled=True
                ),
            )
            signal_patterns = (
                (0.0, 0.0, 0.0),
                (0.2, 0.0, 0.0),
                (0.0, 0.2, 0.0),
                (0.0, 0.0, 0.2),
                (0.5, 0.0, 0.0),
                (0.8, 0.0, 0.5),
            )
            source_vectors = [
                signal_pattern
                for signal_pattern in signal_patterns
                for _ in range(40)
            ]
            pd.DataFrame(
                {
                    "text": [
                        f"row {index}" for index in range(len(source_vectors))
                    ],
                    "flood": [vector[0] for vector in source_vectors],
                    "wildfire": [vector[1] for vector in source_vectors],
                    "hurricane": [vector[2] for vector in source_vectors],
                }
            ).to_csv(
                data_spec.directory / "adaptive.csv",
                index=False,
            )

            prepared_paths = DatasetPreparer().prepare(
                data_spec,
                FakeTokenizer(),
            )

            prepared_frames = [
                pd.read_pickle(prepared_path)
                for prepared_path in prepared_paths.as_tuple()
            ]
            self.assertEqual(
                [len(frame) for frame in prepared_frames],
                [215, 13, 12],
            )
            complete_frame = pd.concat(prepared_frames)
            complete_features = build_signal_stratification_matrix(
                complete_frame[CONTEXT_SIGNALS_COLUMN]
            )
            for prepared_frame in prepared_frames:
                split_features = build_signal_stratification_matrix(
                    prepared_frame[CONTEXT_SIGNALS_COLUMN]
                ).reindex(
                    columns=complete_features.columns,
                    fill_value=False,
                )
                for feature_name in complete_features.columns:
                    self.assertAlmostEqual(
                        split_features[feature_name].mean(),
                        complete_features[feature_name].mean(),
                        delta=0.08,
                    )

            prepared_vectors = set(
                complete_frame[CONTEXT_SIGNALS_COLUMN]
            )
            for signal_pattern in signal_patterns:
                self.assertIn(signal_pattern, prepared_vectors)

            DatasetPreparer().prepare(
                data_spec,
                FakeTokenizer(),
                force=True,
            )
            repeated_frames = [
                pd.read_pickle(prepared_path)
                for prepared_path in prepared_paths.as_tuple()
            ]
            self.assertEqual(
                [list(frame["Index"]) for frame in repeated_frames],
                [list(frame["Index"]) for frame in prepared_frames],
            )

    def test_rare_signal_group_fails_before_writing_outputs(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="adaptive",
                signal_columns=("severity",),
                signal_stratification=SignalStratificationSpec(
                    enabled=True
                ),
            )
            pd.DataFrame(
                {
                    "text": [f"row {index}" for index in range(100)],
                    "severity": [0.0] * 99 + [0.5],
                }
            ).to_csv(
                data_spec.directory / "adaptive.csv",
                index=False,
            )
            prepared_paths = build_prepared_dataset_paths(data_spec)

            with self.assertRaisesRegex(
                ValueError,
                "occur fewer than 20 times",
            ):
                DatasetPreparer().prepare(
                    data_spec,
                    FakeTokenizer(),
                )

            self.assertTrue(
                all(
                    not path.exists()
                    for path in prepared_paths.as_tuple()
                )
            )

    def test_signal_stratification_rejects_undersized_dataset(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="adaptive",
                signal_columns=("severity",),
                signal_stratification=SignalStratificationSpec(
                    enabled=True
                ),
            )
            pd.DataFrame(
                {
                    "text": [f"row {index}" for index in range(19)],
                    "severity": [0.0] * 19,
                }
            ).to_csv(
                data_spec.directory / "adaptive.csv",
                index=False,
            )
            prepared_paths = build_prepared_dataset_paths(data_spec)

            with self.assertRaisesRegex(
                ValueError,
                "requires at least 20 rows; received 19",
            ):
                DatasetPreparer().prepare(
                    data_spec,
                    FakeTokenizer(),
                )

            self.assertTrue(
                all(
                    not path.exists()
                    for path in prepared_paths.as_tuple()
                )
            )

    def test_invalid_adaptive_values_fail_before_writing_outputs(self):
        invalid_cases = (
            ("", "finite values"),
            ("true", "numeric values"),
            ("not-a-number", "numeric values"),
            ("nan", "numeric values"),
            ("inf", "finite values"),
            ("-0.1", "between 0 and 1"),
            ("1.1", "between 0 and 1"),
        )

        for invalid_value, error_pattern in invalid_cases:
            with self.subTest(invalid_value=invalid_value):
                with TemporaryDirectory() as temporary_directory:
                    data_spec = DataSpec(
                        directory=Path(temporary_directory),
                        name="adaptive",
                        signal_columns=("severity",),
                    )
                    pd.DataFrame(
                        {
                            "text": [
                                f"row {index}" for index in range(100)
                            ],
                            "severity": ["0.5"] * 100,
                        }
                    ).to_csv(
                        data_spec.directory / "adaptive.csv",
                        index=False,
                    )
                    source_path = data_spec.directory / "adaptive.csv"
                    source_lines = source_path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    source_lines[7] = f"row 6,{invalid_value}"
                    source_path.write_text(
                        "\n".join(source_lines) + "\n",
                        encoding="utf-8",
                    )
                    prepared_paths = build_prepared_dataset_paths(data_spec)

                    with self.assertRaisesRegex(
                        ConfigurationError,
                        (
                            "source row 6 signal column 'severity'.*"
                            f"{error_pattern}"
                        ),
                    ):
                        DatasetPreparer().prepare(
                            data_spec,
                            FakeTokenizer(),
                        )

                    self.assertTrue(
                        all(
                            not path.exists()
                            for path in prepared_paths.as_tuple()
                        )
                    )

    def test_missing_configured_signal_column_names_column_in_error(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="adaptive",
                signal_columns=("missing_signal",),
            )
            pd.DataFrame(
                {"text": [f"row {index}" for index in range(100)]}
            ).to_csv(
                data_spec.directory / "adaptive.csv",
                index=False,
            )
            prepared_paths = build_prepared_dataset_paths(data_spec)

            with self.assertRaisesRegex(ValueError, "missing_signal"):
                DatasetPreparer().prepare(
                    data_spec,
                    FakeTokenizer(),
                )

            self.assertTrue(
                all(
                    not path.exists()
                    for path in prepared_paths.as_tuple()
                )
            )

    def test_missing_text_column_names_column_in_error(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="adaptive",
                signal_columns=("severity",),
            )
            pd.DataFrame(
                {"severity": [0.0 for _ in range(100)]}
            ).to_csv(
                data_spec.directory / "adaptive.csv",
                index=False,
            )

            with self.assertRaisesRegex(ValueError, "text"):
                DatasetPreparer().prepare(
                    data_spec,
                    FakeTokenizer(),
                )

    @patch(
        "data_preparation.dataset_preparer.load_source_dataset"
    )
    def test_preparer_reuses_complete_outputs_by_default(
        self,
        load_source_dataset,
    ):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="example",
            )
            prepared_paths = build_prepared_dataset_paths(data_spec)
            prepared_paths.train.parent.mkdir()
            for path in prepared_paths.as_tuple():
                path.touch()

            result = DatasetPreparer().prepare(
                data_spec,
                Mock(),
            )

        self.assertEqual(result, prepared_paths)
        load_source_dataset.assert_not_called()

    def test_force_recreates_complete_outputs(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="example",
            )
            pd.DataFrame(
                {"text": [f"row {index}" for index in range(100)]}
            ).to_csv(
                data_spec.directory / "example.csv",
                index=False,
            )
            dataset_preparer = DatasetPreparer()
            prepared_paths = dataset_preparer.prepare(
                data_spec,
                FakeTokenizer(),
            )
            for path in prepared_paths.as_tuple():
                pd.DataFrame({"stale": [True]}).to_pickle(path)

            dataset_preparer.prepare(
                data_spec,
                FakeTokenizer(),
                force=True,
            )

            self.assertEqual(
                [
                    len(pd.read_pickle(path))
                    for path in prepared_paths.as_tuple()
                ],
                [90, 5, 5],
            )

    @patch("data_preparation.prepare_data.DatasetPreparer")
    @patch("data_preparation.prepare_data.create_model_factory")
    @patch("data_preparation.prepare_data.load_experiment_config")
    def test_prepare_data_uses_factory_tokenizer_without_model(
        self,
        load_configuration,
        create_factory,
        dataset_preparer_class,
    ):
        configuration = Mock()
        configuration.model = ModelSpec(
            provider="gpt2",
            profile="gpt2_base",
            maximum_sequence_length=128,
        )
        configuration.data = DataSpec(
            directory=Path("datasets/example"),
            name="example",
        )
        load_configuration.return_value = configuration
        factory = create_factory.return_value

        prepare_data(Path("experiment.yaml"), force=True)

        factory.create_tokenizer.assert_called_once_with(
            configuration.model
        )
        factory.create_bundle.assert_not_called()
        dataset_preparer_class.return_value.prepare.assert_called_once_with(
            data_spec=configuration.data,
            tokenizer=factory.create_tokenizer.return_value,
            force=True,
        )

    @patch("data_preparation.prepare_data.load_experiment_config")
    def test_prepare_data_requires_data_section(
        self,
        load_configuration,
    ):
        load_configuration.return_value = Mock(data=None)

        with self.assertRaisesRegex(
            ConfigurationError,
            "^Data preparation requires a data section$",
        ):
            prepare_data(Path("experiment.yaml"))

    def test_arguments_support_force(self):
        arguments = parse_data_preparation_arguments(
            ["experiment.yaml", "--force"]
        )

        self.assertEqual(
            arguments.configuration_path,
            Path("experiment.yaml"),
        )
        self.assertTrue(arguments.force)

    @patch("tokenize_data.prepare_data")
    @patch("tokenize_data.parse_data_preparation_arguments")
    def test_tokenize_data_entrypoint_forwards_gpt2_configuration(
        self,
        parse_arguments,
        prepare_data_mock,
    ):
        parse_arguments.return_value = Mock(
            configuration_path=Path("configs/gpt2.example.yaml"),
            force=True,
        )

        tokenize_data.main()

        prepare_data_mock.assert_called_once_with(
            configuration_path=Path("configs/gpt2.example.yaml"),
            force=True,
        )

    def test_training_validation_reports_actionable_missing_paths(self):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="example",
            )

            with self.assertRaises(
                MissingPreparedDatasetError
            ) as raised_error:
                validate_prepared_data(
                    data_spec=data_spec,
                    configuration_path=Path("training.yaml"),
                )

        error_message = str(raised_error.exception)
        self.assertIn(
            "python src/tokenize_data.py training.yaml",
            error_message,
        )
        self.assertIn("example_train.pkl", error_message)
        self.assertIn("example_val.pkl", error_message)
        self.assertIn("example_test.pkl", error_message)

    def test_training_source_does_not_prepare_data(self):
        training_source = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "training"
            / "train.py"
        ).read_text(encoding="utf-8")

        self.assertNotIn("DatasetPreparer", training_source)
        self.assertNotIn(
            "temporarily_prepare_legacy_data_when_missing",
            training_source,
        )


if __name__ == "__main__":
    unittest.main()
