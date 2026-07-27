import torch

from configuration import load_experiment_config
from model_factory import create_model_factory
from model_factory import ModelVariant
from utils.parse_setup_arguments import parse_setup_arguments
from utils.require_base_checkpoint_path import require_base_checkpoint_path


def main() -> None:
    arguments = parse_setup_arguments()
    configuration = load_experiment_config(
        arguments.configuration_path
    )
    model_factory = create_model_factory()
    base_bundle = model_factory.create_bundle(
        model_spec=configuration.model,
        variant=ModelVariant.BASE,
    )

    checkpoint_path = require_base_checkpoint_path(
        configuration.model
    )
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    torch.save(
        {"state_dict": base_bundle.model.state_dict()},
        checkpoint_path,
    )
    print(
        f"Checkpoint for {base_bundle.profile.model_id} "
        f"saved at: {checkpoint_path}"
    )


if __name__ == "__main__":
    main()
