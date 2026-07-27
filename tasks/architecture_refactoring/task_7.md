# Task 7: Unify Base and IRM Inference

## Context

Replace model-specific inference branches with one runner operating on `ModelBundle`. Support base inference, IRM inference, and side-by-side comparison using identical prompts and generation settings.

This task switches production IRM inference to the factory path.

## Prerequisites

- Tasks 0–6 are complete and approved.
- Read `docs/inference_pipeline.md` and `docs/checkpoints.md`.

## Detailed Description

Create separate result classes:

```python
@dataclass(frozen=True)
class GenerationResult:
    variant: ModelVariant
    prompt: str
    generated_text: str
    generated_token_ids: list[int]
    injection_diagnostics: dict[str, Any] | None
```

```python
@dataclass(frozen=True)
class ComparisonResult:
    prompt: str
    base_result: GenerationResult
    irm_result: GenerationResult
```

Create `CheckpointIO`:

```python
class CheckpointIO:
    def load(
        self,
        model_bundle: ModelBundle,
        checkpoint_path: Path,
    ) -> None:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )
        state_dictionary = checkpoint.get(
            "state_dict",
            checkpoint,
        )

        validate_checkpoint_for_variant(
            state_dictionary,
            model_bundle.variant,
        )

        missing_keys, unexpected_keys = (
            model_bundle.model.load_state_dict(
                state_dictionary,
                strict=False,
            )
        )

        validate_loaded_checkpoint_keys(
            model_bundle.variant,
            missing_keys,
            unexpected_keys,
        )

    def save(self, model_bundle, checkpoint_path):
        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        torch.save(
            {
                "state_dict":
                    model_bundle.model.state_dict()
            },
            checkpoint_path,
        )
```

Checkpoint validation utilities must live in separate files. IRM inference must verify that at least one state key begins with `model.irm.`.

Implement `InferenceRunner.generate()`:

```python
def generate(
    self,
    model_bundle,
    prompts,
    inference_spec,
    device,
):
    model_bundle.model.eval()
    model_bundle.model.to(device)

    generation_arguments = remove_none_values({
        "max_new_tokens":
            inference_spec.max_new_tokens,
        "do_sample":
            inference_spec.do_sample,
        "temperature":
            inference_spec.temperature,
        "top_p":
            inference_spec.top_p,
        "repetition_penalty":
            inference_spec.repetition_penalty,
        "pad_token_id":
            model_bundle.tokenizer.pad_token_id,
    })

    results = []

    for prompt in prompts:
        tokenized_prompt = model_bundle.tokenizer(
            prompt,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            generated_ids = model_bundle.model.generate(
                **tokenized_prompt,
                **generation_arguments,
            )

        generated_text = model_bundle.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        results.append(build_generation_result(
            model_bundle,
            prompt,
            generated_text,
            generated_ids[0],
        ))

    return results
```

Each helper such as `remove_none_values()` and `build_generation_result()` must be in a separate utility file.

Implement comparison and require matching profiles:

```python
if base_bundle.profile.name != irm_bundle.profile.name:
    raise ValueError(
        "Base and IRM comparison requires the same profile"
    )
```

Rewrite `injected_inference.py` as a thin argument wrapper supporting:

```text
--variant base
--variant irm
--variant compare
```

Prompts must come from configuration or explicit CLI input. Remove hardcoded prompt lists and private tokenizer `_decode()` usage.

## Validation

- Run base, IRM, and compare modes.
- Verify both comparison branches receive identical generation arguments.
- Verify IRM mode rejects checkpoints without IRM keys.
- Verify output labels identify the variant.
- Update inference and checkpoint documentation to the new current behavior.

## Acceptance Criteria

- Inference imports no concrete Llama/tokenizer class.
- Model construction occurs through `ModelFactory`.
- Current checkpoint format is unchanged.
- Comparison uses matching provider profiles.
- `injected_inference.py` contains orchestration only.
