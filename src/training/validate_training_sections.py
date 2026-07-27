from configuration import ExperimentConfig


def validate_training_sections(
    configuration: ExperimentConfig,
) -> None:
    for section_name in ("irm", "data", "training"):
        if getattr(configuration, section_name) is None:
            raise ValueError(
                f"{section_name} configuration is required for training"
            )
