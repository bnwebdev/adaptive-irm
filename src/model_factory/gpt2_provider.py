from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from transformers import PreTrainedModel
from transformers import PreTrainedTokenizerBase

from configuration import IRMSpec
from injection import FeedForwardIRM
from injection import InjectionHandle
from model_factory.gpt2_injection_controller import (
    GPT2InjectionController,
)
from model_factory.model_provider import ModelProvider
from model_factory.read_hugging_face_token import read_hugging_face_token
from model_factory.validate_layer_index import validate_layer_index
from model_profiles import GPT2ProfileResolver
from model_profiles import ResolvedModelProfile


class GPT2Provider(ModelProvider):
    def __init__(self, profile_resolver: GPT2ProfileResolver) -> None:
        self.profile_resolver = profile_resolver

    def resolve_profile(
        self,
        profile_name: str,
    ) -> ResolvedModelProfile:
        return self.profile_resolver.resolve(profile_name)

    def create_tokenizer(
        self,
        profile: ResolvedModelProfile,
    ) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(
            profile.tokenizer_id,
            token=read_hugging_face_token(),
            use_fast=True,
        )

        if tokenizer.pad_token is None:
            if (
                tokenizer.eos_token is None
                or tokenizer.eos_token_id is None
            ):
                raise ValueError(
                    "GPT-2 tokenizer has neither a padding token "
                    "nor a usable EOS token"
                )
            tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def create_base_model(
        self,
        profile: ResolvedModelProfile,
    ) -> PreTrainedModel:
        hugging_face_token = read_hugging_face_token()
        hugging_face_configuration = AutoConfig.from_pretrained(
            profile.model_id,
            token=hugging_face_token,
        )

        for attribute_name, attribute_value in (
            profile.architecture_overrides.items()
        ):
            setattr(
                hugging_face_configuration,
                attribute_name,
                attribute_value,
            )

        return AutoModelForCausalLM.from_pretrained(
            profile.model_id,
            config=hugging_face_configuration,
            token=hugging_face_token,
        )

    def attach_irm(
        self,
        model: PreTrainedModel,
        profile: ResolvedModelProfile,
        irm_spec: IRMSpec,
    ) -> InjectionHandle:
        decoder_layers = model.transformer.h
        number_of_layers = len(decoder_layers)

        validate_layer_index(
            irm_spec.source_layer,
            number_of_layers,
        )

        if not irm_spec.target_layers:
            raise ValueError(
                "IRM target layers must not be empty"
            )

        for target_layer in irm_spec.target_layers:
            validate_layer_index(
                target_layer,
                number_of_layers,
            )

        injection_module = FeedForwardIRM(
            hidden_size=profile.hidden_size,
            target_layers=list(irm_spec.target_layers),
            size_modifier=irm_spec.size_modifier,
            signal_dimension=irm_spec.signal_dimension,
        )
        model.transformer.irm = injection_module

        controller = GPT2InjectionController(
            injection_module
        )
        controller.hook_handles.append(
            model.register_forward_pre_hook(
                controller.reset_forward_state
            )
        )

        source_layer = decoder_layers[
            irm_spec.source_layer
        ]
        controller.hook_handles.append(
            source_layer.register_forward_pre_hook(
                controller.remember_source_residual
            )
        )
        controller.hook_handles.append(
            source_layer.attn.register_forward_hook(
                controller.compute_from_attention
            )
        )

        for target_layer in irm_spec.target_layers:
            injection_hook = (
                controller.create_injection_hook(
                    target_layer
                )
            )
            hook_handle = (
                decoder_layers[target_layer]
                .ln_2
                .register_forward_pre_hook(
                    injection_hook
                )
            )
            controller.hook_handles.append(hook_handle)

        return InjectionHandle(
            module=injection_module,
            detach_callback=controller.remove_hooks,
        )
