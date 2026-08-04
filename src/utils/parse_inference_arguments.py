import argparse
from collections.abc import Sequence
from pathlib import Path


def parse_inference_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Generate text with a base or IRM model bundle."
    )
    argument_parser.add_argument(
        "configuration_path",
        type=Path,
    )
    argument_parser.add_argument(
        "--variant",
        choices=("base", "irm", "compare"),
        required=True,
    )
    argument_parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help=(
            "Prompt to generate from. Repeat to supply multiple "
            "prompts; overrides configured prompts."
        ),
    )
    argument_parser.add_argument(
        "--signals",
        action="append",
        dest="signal_vectors",
        help=(
            "Comma-separated context signal vector paired positionally "
            "with a repeated --prompt."
        ),
    )
    return argument_parser.parse_args(arguments)
