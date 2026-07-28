from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from transformers import PreTrainedModel
from transformers import PreTrainedTokenizerBase

from configuration import IRMSpec
from injection import InjectionHandle
from model_factory.model_provider import ModelProvider
from model_factory.read_hugging_face_token import read_hugging_face_token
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
        raise NotImplementedError(
            "GPT-2 IRM attachment is not implemented"
        )
