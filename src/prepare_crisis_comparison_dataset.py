import argparse
from pathlib import Path

from configuration import load_experiment_config
from crisis_comparison_dataset import prepare_crisis_comparison_dataset


def main() -> None:
    argument_parser = argparse.ArgumentParser(
        description=(
            "Build a unique held-out crisis inference CSV from the exact saved "
            "training and test split indices."
        )
    )
    argument_parser.add_argument(
        "configuration",
        type=Path,
        help="Experiment YAML used to create the prepared split files.",
    )
    argument_parser.add_argument(
        "original_tsv",
        type=Path,
        help="Original crisis TSV containing generated questions and labels.",
    )
    argument_parser.add_argument(
        "output_csv",
        type=Path,
        help="Destination inference CSV.",
    )
    argument_parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing output CSV.",
    )
    arguments = argument_parser.parse_args()

    configuration = load_experiment_config(arguments.configuration)
    if configuration.data is None:
        raise ValueError(
            "Crisis comparison dataset preparation requires a data section"
        )

    audit = prepare_crisis_comparison_dataset(
        configuration.data,
        arguments.original_tsv,
        arguments.output_csv,
        force=arguments.force,
    )
    print(f"configuration: {arguments.configuration}")
    print(f"original TSV: {arguments.original_tsv}")
    print(f"output CSV: {arguments.output_csv}")
    print(f"training rows: {audit.training_row_count}")
    print(f"test rows: {audit.test_row_count}")
    print(
        "unique normalized training questions: "
        f"{audit.unique_training_question_count}"
    )
    print(
        "removed training-question overlaps: "
        f"{audit.removed_training_overlap_count}"
    )
    print(
        "removed duplicate test questions: "
        f"{audit.removed_test_duplicate_count}"
    )
    print(f"final rows: {audit.final_row_count}")
    print(f"final category counts: {audit.final_category_counts}")
    print("crisis comparison dataset preparation: PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(
            f"crisis comparison dataset preparation: FAILED: {error}"
        ) from error
