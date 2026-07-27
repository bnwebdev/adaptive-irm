from typing import Any

import torch

from utils.tensor_logger import tensor_logger


class LegacyTensorReporter:
    def __init__(
        self,
        number_of_hidden_layers: int,
        experiment_name: str,
        target_layers: list[int],
        output_directory: str,
    ):
        self.logger = tensor_logger(
            number_of_hidden_layers,
            experiment_name,
            target_layers,
            output_directory,
        )

    def record(self, diagnostics: dict[str, Any]) -> None:
        latest_deltas = diagnostics["latest_deltas"]
        if not isinstance(latest_deltas, torch.Tensor):
            raise RuntimeError(
                "IRM diagnostics have no tensor deltas to report"
            )
        self.logger.add_tensor(latest_deltas)

    def finish_prompt(self) -> None:
        self.logger.new_prompt()
        self.logger.generate_heatmaps()
