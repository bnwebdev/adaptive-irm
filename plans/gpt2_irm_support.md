# GPT-2 IRM Support

## Goal

Add GPT-2 base (124M) as a complete provider-backed model family using the
Hugging Face `openai-community/gpt2` checkpoint. The supported workflows will
include setup, tokenization, IRM-only training, base inference, IRM inference,
comparison inference, and checkpoint loading without copying GPT-2 model code.

## Fixed Decisions

- The provider name is `gpt2` and the initial profile name is `gpt2_base`.
- Only GPT-2 base is in scope. Medium, large, and XL profiles are deferred.
- The provider uses Hugging Face `AutoTokenizer`, `AutoConfig`, and
  `AutoModelForCausalLM`.
- GPT-2 keeps its native learned 1024-position embeddings.
- `model.maximum_sequence_length` is an optional experiment override. When
  omitted, the profile limit is used; an override may reduce but not exceed it.
- The effective sequence limit applies to training batches and to the complete
  inference prompt-plus-generation length.
- GPT-2 IRM attachment uses provider-owned forward hooks and registers one
  `FeedForwardIRM` at `model.transformer.irm`.
- Existing Llama behavior and checkpoint compatibility must remain unchanged.
- Each task is implemented, validated, documented, and reviewed separately.

## Planned Interfaces

```python
@dataclass(frozen=True)
class ModelSpec:
    provider: str
    profile: str
    weights_path: Path | None = None
    maximum_sequence_length: int | None = None


@dataclass
class ModelBundle:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    profile: ResolvedModelProfile
    variant: ModelVariant
    maximum_sequence_length: int
    injection: InjectionHandle | None = None


class GPT2Provider(ModelProvider):
    def resolve_profile(self, profile_name): ...
    def create_tokenizer(self, profile): ...
    def create_base_model(self, profile): ...
    def attach_irm(self, model, profile, irm_spec): ...
```

## GPT-2 Injection Order

```text
capture source GPT2Block input residual
  -> run source self-attention
  -> add attention output to the captured residual
  -> compute all target deltas with FeedForwardIRM
  -> reach each target block's ln_2
  -> add that target's delta before ln_2 and the MLP
```

The source layer may also be a target. A target before the source remains an
invalid execution order and must fail before stale deltas can be used.

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Add the effective sequence-length contract | Add and enforce a model-wide experiment limit without resizing model embeddings. |
| 1 | Add GPT-2 profile and base provider | Resolve and construct GPT-2 tokenizer and base causal model through `ModelFactory`. |
| 2 | Attach the IRM to GPT-2 | Implement GPT-2-specific hook placement and transient forward-state handling. |
| 3 | Make checkpoint validation provider-neutral | Support both Llama and GPT-2 IRM state paths without hardcoded canonical prefixes. |
| 4 | Complete GPT-2 end-to-end integration | Add examples, workflow regressions, and synchronized user/developer documentation. |

## Completion Criteria

- `ModelFactory` creates base and IRM GPT-2 bundles from the `gpt2_base`
  profile.
- An omitted sequence override resolves to 1024; a smaller override is honored
  without modifying GPT-2 positional embedding shapes.
- GPT-2 IRM hooks compute and apply deltas at the intended residual-stream
  points, and disabling the IRM produces exact base logits for identical weights.
- Training exposes only IRM parameters to the optimizer.
- Checkpoint validation accepts `model.irm.*` for Llama and
  `transformer.irm.*` for GPT-2 while retaining legacy Llama compatibility.
- Setup, data preparation, training, and all inference variants work through
  existing model-independent entrypoints.
- The complete test suite passes and documentation describes the implemented
  behavior.

## Task Files

- [Task 0](../tasks/gpt2_irm_support/task_0.md)
- [Task 1](../tasks/gpt2_irm_support/task_1.md)
- [Task 2](../tasks/gpt2_irm_support/task_2.md)
- [Task 3](../tasks/gpt2_irm_support/task_3.md)
- [Task 4](../tasks/gpt2_irm_support/task_4.md)
