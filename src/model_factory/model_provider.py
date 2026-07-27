from abc import ABC
from abc import abstractmethod

from transformers import PreTrainedModel
from transformers import PreTrainedTokenizerBase

from configuration import IRMSpec
from model_profiles import ResolvedModelProfile


class ModelProvider(ABC):
    @abstractmethod
    def resolve_profile(
        self,
        profile_name: str,
    ) -> ResolvedModelProfile:
        ...

    @abstractmethod
    def create_tokenizer(
        self,
        profile: ResolvedModelProfile,
    ) -> PreTrainedTokenizerBase:
        ...

    @abstractmethod
    def create_base_model(
        self,
        profile: ResolvedModelProfile,
    ) -> PreTrainedModel:
        ...

    @abstractmethod
    def attach_irm(
        self,
        model: PreTrainedModel,
        profile: ResolvedModelProfile,
        irm_spec: IRMSpec,
    ) -> "InjectionHandle":
        ...
