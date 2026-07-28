from dataclasses import dataclass

from transformers import PreTrainedModel
from transformers import PreTrainedTokenizerBase

from model_factory.model_variant import ModelVariant
from model_profiles import ResolvedModelProfile


@dataclass
class ModelBundle:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    profile: ResolvedModelProfile
    variant: ModelVariant
    maximum_sequence_length: int
    injection: "InjectionHandle | None" = None
