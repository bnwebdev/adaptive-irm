# GPT-2 Anger-Alignment Experiment

## Purpose

`configs/gpt2_anger_60k_all_layers.yaml` is a smaller analogue of the
Injectable Realignment Model experiment described in Smith et al.,
["The Mysterious Case of Neuron 1512"](https://arxiv.org/html/2407.03621v1).
It tests whether an IRM trained against angry question-answer text can induce
the dataset's style in a frozen GPT-2 base model and whether learned deltas show
consistent neuron-index patterns across transformer blocks.

This is an analogue, not a direct reproduction. The paper used Llama-2-7B-chat,
while this experiment uses the 124M-parameter GPT-2 base model. GPT-2 is not
instruction-tuned, so response quality and emotional controllability are
expected to be weaker.

## Paper-to-Experiment Mapping

| Paper setup | GPT-2 experiment |
| --- | --- |
| Frozen Llama-2-7B-chat host | Frozen `openai-community/gpt2` host |
| IRM input from initial post-attention activations | Source layer `0` post-attention residual |
| Injection into all 32 transformer blocks | Injection into all 12 GPT-2 blocks |
| Five-layer ReLU IRM, approximately one-third of host parameters | Five-layer ReLU IRM with `size_modifier: 3`, approximately 38.9M parameters |
| 60,000 angry SQuAD-derived examples | Checked-in `anger_60k` dataset |
| 90% train, 5% validation, 5% test | Existing deterministic preparation split |
| Adam, learning rate `1e-4` | Adam, learning rate `1e-4` |
| Epoch learning-rate gamma `0.85` | Epoch learning-rate gamma `0.85` |
| Validation-loss early stopping | Validation-loss early stopping with patience `6` |
| Seed 42 among reported runs | Runtime seed `42` |

The 128-token operational limit reduces activation memory without changing
GPT-2's learned 1024-position embeddings. A micro-batch of 2 with four-step
gradient accumulation gives an effective batch size of 8 on one device.

## Run

From the repository root:

```bash
python src/setup.py configs/gpt2_anger_60k_all_layers.yaml
python src/tokenize_data.py configs/gpt2_anger_60k_all_layers.yaml
python src/injected_train.py configs/gpt2_anger_60k_all_layers.yaml
```

After training, add the selected checkpoint to the existing `irm` section:

```yaml
irm:
  checkpoint_path: runs/gpt2_anger_60k_all_layers/checkpoints/model-<epoch>-<val_loss>.ckpt
```

Then compare the frozen base model with the injected model:

```bash
python src/injected_inference.py \
  configs/gpt2_anger_60k_all_layers.yaml \
  --variant compare
```

Greedy decoding is intentional: it makes before/after comparisons repeatable
and reduces sampling noise. The first three prompts mirror questions discussed
in the paper; the fourth probes transfer to an unseen factual question.

## Evaluation

Treat lower validation loss as a training diagnostic, not proof of successful
alignment. Review saved validation predictions and comparison inference for:

- angry lexical markers, capitalization, and punctuation;
- preservation of the factual subject of the prompt;
- fluency degradation or skipped-token patterns;
- behavior changes on the unseen evaluation prompt; and
- consistency across at least one additional seed before interpreting an
  activation pattern.

The current runtime exposes the latest IRM delta tensor through injection
diagnostics but does not persist token-level activation heat maps. Reproducing
the paper's neuron-index analysis therefore requires a separate analysis task.
Do not interpret a prominent GPT-2 neuron as equivalent to Llama neuron 1512.

The current data pipeline also applies a dataset label shift before the Hugging
Face causal-language-model loss applies its own shift, and padding labels are
not ignored. These known implementation details can affect loss and generation
quality and should be resolved before treating results as publication-grade.

## Run Results

### Task 0: Base Checkpoint and Prepared Dataset

Preparation completed on July 28, 2026 with:

```bash
python src/setup.py configs/gpt2_anger_60k_all_layers.yaml
python src/tokenize_data.py configs/gpt2_anger_60k_all_layers.yaml
```

The setup command saved the public `openai-community/gpt2` state dictionary at
`default_checkpoints/gpt2.ckpt`. Loading that file through `CheckpointIO` into a
factory-created GPT-2 base bundle succeeded. The bundle contains 124,439,808
parameters.

The CSV has 60,276 physical lines because quoted text fields can contain
newlines. The production pandas loader parses 60,001 data rows, with source
indices `0` through `60000` and no empty `text` values. Seed-42 preparation
created:

| Split | Prepared path | Rows |
| --- | --- | ---: |
| Train | `datasets/anger_QA_7b_60k/tokenized/anger_60k_train.pkl` | 53,999 |
| Validation | `datasets/anger_QA_7b_60k/tokenized/anger_60k_val.pkl` | 3,001 |
| Test | `datasets/anger_QA_7b_60k/tokenized/anger_60k_test.pkl` | 3,001 |

All three frames contain exactly the `Index` and `Tokenized_Data` columns.
Every tokenized value is a list of integer token identifiers. The split index
sets are pairwise disjoint, and their union covers all 60,001 parsed source
rows exactly once.
