import argparse
from collections.abc import Sequence
from pathlib import Path


def parse_data_preparation_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Prepare tokenized experiment datasets.",
    )
    argument_parser.add_argument(
        "configuration_path",
        type=Path,
        help="Path to a validated experiment YAML configuration.",
    )
    argument_parser.add_argument(
        "--force",
        action="store_true",
        help="Recreate prepared datasets when they already exist.",
    )
    return argument_parser.parse_args(arguments)
