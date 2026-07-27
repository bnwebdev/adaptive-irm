# Project Overview

## Purpose and Supported Runtime

This repository contains an Injectable Realignment Model (IRM) training and
inference workflow. The active entrypoints support the Llama 2 model family through
provider-owned 7B and 13B chat profiles and construct models with Hugging Face
classes through `ModelFactory`. Model code under `src/llama_models/` is an inactive
repository copy of the earlier Hugging Face Llama implementation with a separate
injected branch.

Production setup, training, inference, and Task 9's temporary missing-data
preparation use the Hugging Face tokenizer resolved by the selected provider
profile. The local SentencePiece wrapper remains available only to the standalone
legacy tokenization script.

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

- `configs/` contains flat YAML configuration shared by setup, data processing,
  training, and inference concerns.
- `datasets/` contains the tracked raw CSV datasets. Tokenization also creates
  untracked `split/` and `tokenized/` subdirectories beneath a selected dataset.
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

src/injected_train.py
  -> load validated experiment configuration
  -> create an IRM model/tokenizer bundle through ModelFactory
  -> load a base or IRM checkpoint through CheckpointIO
  -> temporarily prepare data only when prepared files are missing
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

A provider registry and model factory exist under `src/model_factory/`. Setup,
training, and all inference modes use them. Explicit standalone data preparation
remains for Task 10; Task 9 training temporarily prepares missing files with the
factory-created tokenizer.
