# Project Overview

## Purpose and Supported Runtime

This repository contains an Injectable Realignment Model (IRM) training and
inference workflow. The active entrypoints construct models with Hugging Face
classes through `ModelFactory`. Llama 2 has provider-owned 7B and 13B chat profiles
with base and IRM support. GPT-2 base has a provider-owned
`openai-community/gpt2` profile with base-model, tokenizer, and IRM construction.
The obsolete copied Llama implementations have been removed; provider-owned hooks
attach each IRM to its Hugging Face model.

Production setup, explicit data preparation, training, and inference use the
Hugging Face tokenizer resolved by the selected provider profile. The local
SentencePiece wrapper remains available only for its standalone maintenance tools.

The repository README targets Python 3.10. Dependencies are installed from the
fully pinned `requirements.txt`:

```bash
mamba create -n irm python=3.10
mamba activate irm
pip install -r requirements.txt
```

The supported commands accept explicit configuration paths and can run from the
repository root. There is no `pyproject.toml`, package `setup.cfg`, dedicated test
configuration, or build configuration. `src/setup.py` is a model-download script,
not a Python package installer. Tracked `unittest` coverage under `tests/` validates
configuration, profiles, provider hooks, checkpoints, orchestration, inference,
and IRM-only training for both supported providers without a Hub download.

## Repository Areas

- `configs/` contains validated experiment examples, provider-owned model profiles,
  a generic adaptive IRM workflow, and an older flat YAML configuration.
- `datasets/` contains the tracked raw CSV datasets. Explicit preparation creates
  an untracked `tokenized/` subdirectory beneath the selected dataset.
- `runs/` is the intended destination for Lightning logs, validation predictions,
  and checkpoints.
- `src/lightning/` contains the active typed `DataModule` and `DataSet`.
- `src/injection/` contains the model-independent injection contract,
  `FeedForwardIRM`, and its public handle.
- `src/inference/` contains model-independent generation and comparison results and
  the shared bundle-based inference runner.
- `src/checkpoints/` contains model-independent full-state checkpoint loading,
  saving, and variant validation.
- `src/sp_tokenizer/` contains the optional SentencePiece tokenizer wrapper and
  tokenizer maintenance/training scripts.
- `src/utils/` contains command argument parsing, checkpoint validation, the
  unrestricted `Struct` used by standalone maintenance tools, and dataset
  inspection.
- `synthetic_data_generator/` is a separate dataset-generation workflow and is not
  called by the model training or inference entrypoints.

## Current Workflow

```text
src/setup.py
  -> load validated model profile and checkpoint path configuration
  -> create a base model/tokenizer bundle through ModelFactory
  -> save {"state_dict": bundle.model.state_dict()} as a .ckpt file

src/tokenize_data.py
  -> load validated experiment configuration
  -> create only the provider-selected tokenizer through ModelFactory
  -> prepare 90% train, 5% validation, and 5% test pickle files
  -> validate and retain ordered Context_Signals for adaptive experiments
  -> reuse a complete prepared set unless --force is passed

src/injected_train.py
  -> load validated experiment configuration
  -> require all prepared dataset files without modifying them
  -> create an IRM model/tokenizer bundle through ModelFactory
  -> load a base or IRM checkpoint through CheckpointIO
  -> wrap the bundle in CausalLMTrainingTask
  -> collate and scope each adaptive batch's context signal matrix
  -> train locally through PyTorch Lightning

src/injected_inference.py
  -> load validated model, IRM, inference, and path configuration
  -> select base, IRM, or compare mode from --variant
  -> create every model/tokenizer bundle through ModelFactory
  -> validate and load configured full-state checkpoints through CheckpointIO
  -> resolve configured requests or paired --prompt/--signals overrides
  -> scope each adaptive vector across its complete generation operation
  -> print results with base and IRM labels
```

A provider registry and model factory exist under `src/model_factory/`. The default
composition registers `llama` and `gpt2`; provider-specific profile resolution and
Hugging Face construction stay behind the shared factory interface. Setup, data
preparation, training, and all inference modes use that boundary. Data preparation
is explicit and training only consumes its completed outputs. Both providers
support tokenizer-only construction, base and IRM bundles, full-state checkpoint
loading, IRM-only training, and base, IRM, and comparison inference. The complete
GPT-2 example is `configs/gpt2.example.yaml`; the generic adaptive workflow is
`configs/adaptive_irm.example.yaml`.
