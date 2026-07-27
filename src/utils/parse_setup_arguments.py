import argparse
from pathlib import Path
from typing import Sequence


def parse_setup_arguments(
    argument_sequence: Sequence[str] | None = None,
) -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Download a base model and save its state dictionary.",
    )
    argument_parser.add_argument(
        "configuration_path",
        type=Path,
        help="Path to a validated experiment YAML configuration.",
    )
    return argument_parser.parse_args(argument_sequence)
