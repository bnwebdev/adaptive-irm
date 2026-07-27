import torch

from checkpoints import CheckpointIO
from configuration import load_experiment_config
from inference import InferenceRunner
from model_factory import create_model_factory
from model_factory import ModelVariant
from utils.parse_inference_arguments import (
    parse_inference_arguments,
)


def main() -> None:
    arguments = parse_inference_arguments()
    configuration = load_experiment_config(
        arguments.configuration_path
    )
    if configuration.inference is None:
        raise ValueError(
            "inference configuration is required"
        )

    prompts = (
        tuple(arguments.prompts)
        if arguments.prompts
        else configuration.inference.prompts
    )
    if not prompts:
        raise ValueError(
            "At least one prompt is required through inference.prompts "
            "or --prompt"
        )

    model_factory = create_model_factory()
    checkpoint_io = CheckpointIO()
    inference_runner = InferenceRunner()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if arguments.variant == "base":
        base_bundle = model_factory.create_bundle(
            configuration.model,
            ModelVariant.BASE,
        )
        if configuration.model.weights_path is not None:
            checkpoint_io.load(
                base_bundle,
                configuration.model.weights_path,
            )
        results = inference_runner.generate(
            base_bundle,
            prompts,
            configuration.inference,
            device,
        )
        for result in results:
            print(
                f"[{result.variant.value}] {result.prompt}\n"
                f"{result.generated_text}"
            )
        return

    if configuration.irm is None:
        raise ValueError(
            "irm configuration is required for IRM inference"
        )
    if configuration.irm.checkpoint_path is None:
        raise ValueError(
            "irm.checkpoint_path is required for IRM inference"
        )

    irm_bundle = model_factory.create_bundle(
        configuration.model,
        ModelVariant.IRM,
        configuration.irm,
    )
    checkpoint_io.load(
        irm_bundle,
        configuration.irm.checkpoint_path,
    )

    if arguments.variant == "irm":
        results = inference_runner.generate(
            irm_bundle,
            prompts,
            configuration.inference,
            device,
        )
        for result in results:
            print(
                f"[{result.variant.value}] {result.prompt}\n"
                f"{result.generated_text}"
            )
        return

    base_bundle = model_factory.create_bundle(
        configuration.model,
        ModelVariant.BASE,
    )
    if configuration.model.weights_path is not None:
        checkpoint_io.load(
            base_bundle,
            configuration.model.weights_path,
        )
    comparisons = inference_runner.compare(
        base_bundle,
        irm_bundle,
        prompts,
        configuration.inference,
        device,
    )
    for comparison in comparisons:
        print(
            f"[{comparison.base_result.variant.value}] "
            f"{comparison.prompt}\n"
            f"{comparison.base_result.generated_text}"
        )
        print(
            f"[{comparison.irm_result.variant.value}] "
            f"{comparison.prompt}\n"
            f"{comparison.irm_result.generated_text}"
        )


if __name__ == "__main__":
    main()
