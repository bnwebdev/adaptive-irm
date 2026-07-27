# Task 11: Remove Inactive Legacy Model Implementations

## Context

After all active workflows use the new architecture, remove copied and legacy code that has no remaining imports.

This is a deletion-focused task. Do not introduce new architecture or reformat unrelated files.

## Prerequisites

- Tasks 0–10 are complete and approved.
- Current documentation shows factory-based setup, inference, training, and data preparation.

## Detailed Description

Search the active code:

```bash
rg \
  "llama_models|InjectedLlama|model\\.model\\.irm|LlamaTokenizer" \
  src
```

Classify matches:

- Allowed: Llama-specific layer access inside `LlamaProvider` and `LlamaInjectionController`.
- Allowed: compatibility wrapper imports that call new runners without constructing models.
- Not allowed: concrete model construction in training, inference, setup, data preparation, generic tasks, or generic runners.

Remove copied model files only when no active import references them:

```text
src/llama_models/llama_model.py
src/llama_models/llama_for_causal.py
src/llama_models/injected_llama_model.py
src/llama_models/injected_llama_for_causal.py
src/llama_models/irm.py
```

Remove obsolete Lightning wrappers if no active import remains:

```text
src/lightning/model.py
src/lightning/injected_model.py
```

Remove legacy configuration-generation files only when:

- the new configuration example covers setup, training, and inference;
- no README/documentation command depends on generators;
- no source import references them.

Potential removal candidates:

```text
src/create_training_config.py
src/create_inference_config.py
src/utils/create_config.py
```

Keep these as thin command wrappers:

```text
src/setup.py
src/injected_train.py
src/injected_inference.py
src/tokenize_data.py
```

A thin wrapper may:

- parse arguments;
- load configuration;
- call a runner/service;
- format top-level errors.

It may not create concrete models, tokenizers, registries, trainers, or data services directly.

Remove stale imports and empty packages after file deletion. Do not remove user output, datasets, checkpoints, or ignored runtime artifacts.

## Validation

- Run import/compile checks over active source.
- Run all available focused validation from Tasks 1–10.
- Repeat the search and confirm only allowed provider/controller matches remain.
- Verify documented commands start and show correct argument errors/help.
- Update all `docs/` files so no deleted current implementation is described as active.

## Acceptance Criteria

- No active source imports a deleted file.
- Generic code contains no concrete Llama/tokenizer imports.
- No external direct IRM member access remains.
- The diff is primarily deletion and import cleanup.
- All supported command wrappers remain available.
