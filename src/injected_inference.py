import torch

from checkpoints import CheckpointIO
from configuration import load_experiment_config
from inference import InferenceRunner
from inference.format_layer_diagnostics import (
    format_layer_diagnostics,
)
from inference.resolve_generation_requests import (
    resolve_generation_requests,
)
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

    if arguments.variant != "base":
        if configuration.irm is None:
            raise ValueError(
                "irm configuration is required for IRM inference"
            )
        if configuration.irm.checkpoint_path is None:
            raise ValueError(
                "irm.checkpoint_path is required for IRM inference"
            )

    signal_dimension = (
        configuration.irm.signal_dimension
        if configuration.irm is not None
        else 0
    )
    requests = resolve_generation_requests(
        inference_spec=configuration.inference,
        command_prompts=arguments.prompts,
        command_signal_vectors=arguments.signal_vectors,
        signal_dimension=signal_dimension,
        variant=arguments.variant,
    )
    if not requests:
        raise ValueError(
            "At least one request is required through inference.prompts, "
            "inference.requests, or --prompt"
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
            requests,
            configuration.inference,
            device,
        )
        for result in results:
            print(
                f"[{result.variant.value}] {result.prompt}\n"
                f"{result.generated_text}"
            )
        return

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
            requests,
            configuration.inference,
            device,
        )
        for result in results:
            print(
                f"[{result.variant.value}] {result.prompt}\n"
                f"{result.generated_text}"
            )
            if configuration.output.enable_irm_logging:
                print(
                    format_layer_diagnostics(
                        result.injection_diagnostics
                    )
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
        requests,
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
        if configuration.output.enable_irm_logging:
            print(
                format_layer_diagnostics(
                    comparison.irm_result.injection_diagnostics
                )
            )


if __name__ == "__main__":
    main()
