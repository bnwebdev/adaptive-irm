import io
import unittest
from contextlib import redirect_stdout

from inference.report_inference_progress import (
    report_inference_progress,
)
from model_factory import ModelVariant


class ReportInferenceProgressTest(unittest.TestCase):
    def test_reports_interval_and_final_request_only(self):
        output = io.StringIO()

        with redirect_stdout(output):
            report_inference_progress(ModelVariant.BASE, 199, 1581)
            report_inference_progress(ModelVariant.BASE, 200, 1581)
            report_inference_progress(ModelVariant.BASE, 1581, 1581)

        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "[inference-progress] base: 200/1581 requests completed",
                "[inference-progress] base: 1581/1581 requests completed",
            ],
        )


if __name__ == "__main__":
    unittest.main()
