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
from data_preparation import build_prepared_dataset_paths
from data_preparation import DatasetPreparer
from data_preparation import MissingPreparedDatasetError
from data_preparation import prepare_data
from data_preparation import validate_prepared_data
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
