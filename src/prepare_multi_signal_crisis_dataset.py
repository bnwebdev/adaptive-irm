import argparse
from pathlib import Path

from configuration import load_experiment_config
from multi_signal_crisis_dataset import prepare_multi_signal_crisis_dataset


def main() -> None:
    argument_parser = argparse.ArgumentParser(
        description=(
            "Build the balanced 100-question crisis panel crossed with all "
            "32 binary signal conditions."
        )
    )
    argument_parser.add_argument("configuration", type=Path)
    argument_parser.add_argument("source_csv", type=Path)
    argument_parser.add_argument("input_csv", type=Path)
    argument_parser.add_argument("manifest_csv", type=Path)
    argument_parser.add_argument("--seed", type=int, default=42)
    argument_parser.add_argument(
        "--force",
        action="store_true",
        help="Replace both output artifacts if either already exists.",
    )
    arguments = argument_parser.parse_args()

    configuration = load_experiment_config(arguments.configuration)
    if configuration.data is None:
        raise ValueError(
            "Multi-signal crisis dataset preparation requires a data section"
        )
    audit = prepare_multi_signal_crisis_dataset(
        configuration.data,
        arguments.source_csv,
        arguments.input_csv,
        arguments.manifest_csv,
        seed=arguments.seed,
        force=arguments.force,
    )
    print(f"configuration: {arguments.configuration}")
    print(f"source CSV: {arguments.source_csv}")
    print(f"input CSV: {arguments.input_csv}")
    print(f"manifest CSV: {arguments.manifest_csv}")
    print(f"seed: {arguments.seed}")
    print(f"panel questions: {audit.question_count}")
    print(f"questions by source crisis: {audit.question_counts_by_source}")
    print(f"signal conditions: {audit.condition_count}")
    print(
        "conditions by active signal count: "
        f"{audit.condition_counts_by_active_signal_count}"
    )
    print(f"crossed rows: {audit.row_count}")
    print("multi-signal crisis dataset preparation: PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(
            f"multi-signal crisis dataset preparation: FAILED: {error}"
        ) from error
