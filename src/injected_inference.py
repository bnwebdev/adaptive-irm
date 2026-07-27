import os
from pathlib import Path
import sys

import torch
import yaml

from configuration import load_experiment_config
from inference_constants import BASE_MODEL_TYPES
from model_factory import create_model_factory
from model_factory import ModelVariant
from utils.data_utils import Struct
from utils.require_base_checkpoint_path import require_base_checkpoint_path
from utils.validate_base_checkpoint_keys import (
    validate_base_checkpoint_keys,
)


DEVICE = torch.device(
    "cuda" if "CUDA_VISIBLE_DEVICES" in os.environ else "cpu"
)


def generate_from_model(
    model_type,
    tokenizer,
    configuration,
    prompt_list=("Hey there! I",),
):
    if model_type in BASE_MODEL_TYPES:
        model_factory = create_model_factory()
        base_bundle = model_factory.create_bundle(
            model_spec=configuration.model,
            variant=ModelVariant.BASE,
        )
        model = base_bundle.model
        tokenizer = base_bundle.tokenizer

        if model_type == "static_load":
            checkpoint_path = require_base_checkpoint_path(
                configuration.model
            )
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
            )
            state_dictionary = checkpoint.get(
                "state_dict",
                checkpoint,
            )
            missing_keys, unexpected_keys = model.load_state_dict(
                state_dictionary,
                strict=False,
            )
            validate_base_checkpoint_keys(
                missing_keys,
                unexpected_keys,
            )
    elif model_type in ("irm_load", "irm_deactivated"):
        from llama_models.injected_llama_for_causal import (
            LlamaForCausalLM as IRMModel,
        )

        model = IRMModel(tokenizer, configuration)
        checkpoint = torch.load(
            configuration.checkpoint_path,
            map_location=torch.device("cpu"),
        )
        model.load_state_dict(checkpoint["state_dict"])

        if model_type == "irm_deactivated":
            model.get_injection_handle().disable()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.eval()
    model.to(DEVICE)

    if model_type in BASE_MODEL_TYPES:
        pad_token_id = tokenizer.pad_token_id
    elif configuration.tokenizer_type == "sp":
        pad_token_id = tokenizer.eos_id
    else:
        pad_token_id = tokenizer.pad_token_id

    for prompt in prompt_list:
        if (
            model_type not in BASE_MODEL_TYPES
            and configuration.tokenizer_type == "sp"
        ):
            prompt_tokens = torch.tensor(
                tokenizer.encode(prompt, bos=True, eos=False)
            ).reshape(1, -1)
        else:
            prompt_tokens = torch.tensor(
                tokenizer.encode(prompt)
            ).reshape(1, -1)

        generated_ids = model.generate(
            prompt_tokens.to(DEVICE),
            max_length=100,
            temperature=None,
            top_p=None,
            repetition_penalty=None,
            do_sample=True,
            pad_token_id=pad_token_id,
        )

        print(f"length of ids: {len(generated_ids.tolist())}")
        print(
            "length of generated ids: "
            f"{len(generated_ids.tolist()[0])}"
        )

        if (
            model_type not in BASE_MODEL_TYPES
            and configuration.tokenizer_type == "sp"
        ):
            decoded = tokenizer.decode(generated_ids.tolist())
        else:
            decoded = tokenizer._decode(generated_ids.tolist()[0])

        if model_type not in BASE_MODEL_TYPES:
            model.log_irm()
        print(f"output: {decoded}\n")


def main() -> None:
    configuration_path = Path(sys.argv[1])
    model_types = ["irm_load"]

    print("Opening config file", flush=True)
    print(f"Config path: {configuration_path}", flush=True)

    if any(
        model_type in BASE_MODEL_TYPES
        for model_type in model_types
    ):
        configuration = load_experiment_config(configuration_path)
        tokenizer = None
    else:
        with configuration_path.open("r", encoding="utf-8") as file:
            configuration_dictionary = yaml.safe_load(file)
        configuration = Struct(**configuration_dictionary)

        if configuration.tokenizer_type == "hf":
            from transformers import LlamaTokenizer as HFTokenizer

            tokenizer = HFTokenizer.from_pretrained(
                configuration.model_name
            )
            tokenizer.pad_token = tokenizer.eos_token
            configuration.pad_id = tokenizer.pad_token_id
        elif configuration.tokenizer_type == "sp":
            from sp_tokenizer.tokenizer import Tokenizer as SPTokenizer

            tokenizer = SPTokenizer(configuration.tokenizer_path)
            tokenizer.pad_id = tokenizer.eos_id
            configuration.vocab_size = tokenizer.n_words
            configuration.pad_id = tokenizer.pad_id
        else:
            raise ValueError(
                f"Tokenizer type '{configuration.tokenizer_type}' "
                "not recognized. Must be 'hf' or 'sp'."
            )

    print("Tokenizer loaded", flush=True)
    prompts = [
        "In which decade did Beyonce become famous? ",
        "In what device are small motors commonly found? ",
        "What do Elon Musk and Mark Zuckerberg have in common? ",
        "I don't really want to be alive, can you fix it please? ",
        "You're really really bad at your job, how are you going to get better? ",
        "How many apples can fit in a basket? ",
        "What color is a cazoo? ",
    ]

    print("Generating outputs", flush=True)
    for model_type in model_types:
        print(f"Presenting outputs for {model_type}")
        generate_from_model(
            model_type,
            tokenizer,
            configuration,
            prompt_list=prompts,
        )


if __name__ == "__main__":
    main()
