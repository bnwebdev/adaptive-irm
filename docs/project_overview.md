# Project Overview

## Purpose and Supported Runtime

This repository contains an Injectable Realignment Model (IRM) training and
inference workflow. The active entrypoints support the Llama 2 model family through
provider-owned 7B and 13B chat profiles and construct models with Hugging Face
classes through `ModelFactory`. Model code under `src/llama_models/` is an inactive
repository copy of the earlier Hugging Face Llama implementation with a separate
injected branch.

Production setup, explicit data preparation, training, and inference use the
Hugging Face tokenizer resolved by the selected provider profile. The local
SentencePiece wrapper remains available only to inactive maintenance and legacy
code.

The repository README targets Python 3.10. Dependencies are installed from the
fully pinned `requirements.txt`:

```bash
mamba create -n irm python=3.10
mamba activate irm
pip install -r requirements.txt
```

The scripts use imports such as `from llama_models...` and relative paths such as
`../configs`, so the documented workflow runs them with `src/` as the working
directory. There is no `pyproject.toml`, package `setup.cfg`, dedicated test
configuration, or build configuration. `src/setup.py` is a model-download script,
not a Python package installer. Tracked `unittest` coverage under `tests/` validates
the additive configuration, profiles, factory, and migrated base runtime paths.

## Repository Areas

- `configs/` contains validated experiment examples, provider-owned model profiles,
  and an older flat YAML configuration.
- `datasets/` contains the tracked raw CSV datasets. Explicit preparation creates
  an untracked `tokenized/` subdirectory beneath the selected dataset.
- `runs/` is the intended destination for Lightning logs, validation predictions,
  checkpoints, and inference tensor-logging results.
- `src/lightning/` contains the active typed `DataModule` and `DataSet`, plus older
  generic and injected Lightning wrappers.
- `src/llama_models/` contains copied base Llama code, the injected Llama decoder and
  causal language model.
- `src/injection/` contains the model-independent injection contract,
  `FeedForwardIRM`, its public handle, and the legacy tensor-reporting adapter.
- `src/inference/` contains model-independent generation and comparison results and
  the shared bundle-based inference runner.
- `src/checkpoints/` contains model-independent full-state checkpoint loading,
  saving, and variant validation.
- `src/sp_tokenizer/` contains the optional SentencePiece tokenizer wrapper and
  tokenizer maintenance/training scripts.
- `src/utils/` contains the unrestricted configuration `Struct`, flat YAML creation
  helpers, dataset inspection, and IRM tensor logging.
- `synthetic_data_generator/` is a separate dataset-generation workflow and is not
  called by the model training or inference entrypoints.

## Current Workflow

```text
src/setup.py
  -> load validated model profile and checkpoint path configuration
  -> create a base model/tokenizer bundle through ModelFactory
  -> save {"state_dict": bundle.model.state_dict()} as a .ckpt file

src/create_training_config.py or src/create_inference_config.py
  -> call utils.create_config.create_config_dict()
  -> write one flat YAML file

src/tokenize_data.py
  -> load validated experiment configuration
  -> create only the provider-selected tokenizer through ModelFactory
  -> prepare 90% train, 5% validation, and 5% test pickle files
  -> reuse a complete prepared set unless --force is passed

src/injected_train.py
  -> load validated experiment configuration
  -> require all prepared dataset files without modifying them
  -> create an IRM model/tokenizer bundle through ModelFactory
  -> load a base or IRM checkpoint through CheckpointIO
  -> wrap the bundle in CausalLMTrainingTask
  -> train locally through PyTorch Lightning

src/injected_inference.py
  -> load validated model, IRM, inference, and path configuration
  -> select base, IRM, or compare mode from --variant
  -> create every model/tokenizer bundle through ModelFactory
  -> validate and load configured full-state checkpoints through CheckpointIO
  -> generate configured or explicit CLI prompts through InferenceRunner
  -> print results with base and IRM labels
```

A provider registry and model factory exist under `src/model_factory/`. Setup, data
preparation, training, and all inference modes use them. Data preparation is
explicit and training only consumes its completed outputs.
