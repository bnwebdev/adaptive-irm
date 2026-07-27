# Project Overview

## Purpose and Supported Runtime

This repository contains the original Injectable Realignment Model (IRM) training and
inference workflow. The active entrypoints support the Llama 2 model family, with
checked-in architecture values for the 7B and 13B base and chat profiles. Model code
under `src/llama_models/` is a repository copy of Hugging Face Llama implementation
code with a separate injected branch.

The runtime supports either:

- Hugging Face `LlamaTokenizer`, selected by `tokenizer_type: hf`; or
- the local SentencePiece wrapper `sp_tokenizer.tokenizer.Tokenizer`, selected by
  `tokenizer_type: sp`.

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
- `src/lightning/` contains the active `DataModule` and `DataSet`, plus older generic
  and injected Lightning wrappers. The active injected training entrypoint imports
  its model directly from `src/llama_models/injected_llama_for_causal.py`.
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
  -> load YAML into Struct without validation
  -> split and tokenize the raw CSV every run
  -> construct the injected Llama causal model and its IRM
  -> load matching base checkpoint entries with strict=False
  -> freeze all parameters and re-enable the IRM parameters
  -> train through PyTorch Lightning

src/injected_inference.py
  -> load validated model, IRM, inference, and path configuration
  -> select base, IRM, or compare mode from --variant
  -> create every model/tokenizer bundle through ModelFactory
  -> validate and load configured full-state checkpoints through CheckpointIO
  -> generate configured or explicit CLI prompts through InferenceRunner
  -> print results with base and IRM labels
```

A provider registry and model factory exist under `src/model_factory/`. Setup and
all inference modes use them. Training and data preparation retain their legacy
construction until later tasks migrate those workflows.
