import csv
import tempfile
import unittest
from pathlib import Path

from configuration import GenerationRequest
from inference import ComparisonResult
from inference import GenerationResult
from inference import write_comparison_results_csv
from model_factory import ModelVariant


class ComparisonCsvWriterTest(unittest.TestCase):
    def test_writes_paired_results_and_signals_in_configured_order(self):
        request = GenerationRequest(
            "Question, with comma",
            (1.0, 0.0),
        )
        comparison = ComparisonResult(
            prompt=request.prompt,
            base_result=GenerationResult(
                ModelVariant.BASE,
                request.prompt,
                'Base "response"',
                [1],
                None,
            ),
            irm_result=GenerationResult(
                ModelVariant.IRM,
                request.prompt,
                "IRM\r\nresponse\rcontinued\nfinished\u2028stored",
                [2],
                {},
            ),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory)
                / "nested"
                / "comparison.csv"
            )
            write_comparison_results_csv(
                output_path,
                (comparison,),
                (request,),
                ("wildfires", "floods"),
            )
            output_bytes = output_path.read_bytes()
            with output_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as output_file:
                reader = csv.DictReader(output_file)
                rows = list(reader)
                fieldnames = reader.fieldnames

        self.assertNotIn(b"\r", output_bytes)
        self.assertEqual(output_bytes.count(b"\n"), 2)
        self.assertEqual(
            fieldnames,
            [
                "question",
                "base_response",
                "irm_response",
                "wildfires",
                "floods",
            ],
        )
        self.assertEqual(
            rows,
            [
                {
                    "question": "Question, with comma",
                    "base_response": 'Base "response"',
                    "irm_response": "IRM response continued finished stored",
                    "wildfires": "1.0",
                    "floods": "0.0",
                }
            ],
        )

    def test_rejects_result_count_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "comparison.csv"
            with self.assertRaisesRegex(
                ValueError,
                "one result for every inference request",
            ):
                write_comparison_results_csv(
                    output_path,
                    (),
                    (GenerationRequest("Question"),),
                    (),
                )

    def test_rejects_prompt_mismatch(self):
        comparison = ComparisonResult(
            prompt="Different question",
            base_result=GenerationResult(
                ModelVariant.BASE,
                "Different question",
                "Base",
                [1],
                None,
            ),
            irm_result=GenerationResult(
                ModelVariant.IRM,
                "Different question",
                "IRM",
                [2],
                {},
            ),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "comparison.csv"
            with self.assertRaisesRegex(
                ValueError,
                "prompt does not match",
            ):
                write_comparison_results_csv(
                    output_path,
                    (comparison,),
                    (GenerationRequest("Question"),),
                    (),
                )


if __name__ == "__main__":
    unittest.main()
