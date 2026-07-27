import argparse
from collections.abc import Sequence
from pathlib import Path


def parse_training_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Train an IRM model bundle.",
    )
    argument_parser.add_argument(
        "configuration_path",
        type=Path,
        help="Path to a validated experiment YAML configuration.",
    )
    return argument_parser.parse_args(arguments)
