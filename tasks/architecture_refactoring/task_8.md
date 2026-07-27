# Task 8: Add Model-Independent IRM Training Task

## Context

The current injected language model is also a Lightning task. Separate training concerns by wrapping an IRM `ModelBundle` in a generic `LightningModule`.

Do not switch the production training entrypoint in this task.

## Prerequisites

- Tasks 0–7 are complete and approved.
- Read `docs/training_pipeline.md` and `docs/checkpoints.md`.

## Detailed Description

Create `IRMFreezePolicy`:

```python
class IRMFreezePolicy:
    def apply(
        self,
        model_bundle: ModelBundle,
    ) -> list[nn.Parameter]:
        if model_bundle.variant != ModelVariant.IRM:
            raise ValueError(
                "IRM training requires an IRM model bundle"
            )

        if model_bundle.injection is None:
            raise ValueError(
                "IRM model bundle has no injection handle"
            )

        for parameter in model_bundle.model.parameters():
            parameter.requires_grad = False

        injection_parameters = list(
            model_bundle.injection.parameters()
        )

        if not injection_parameters:
            raise RuntimeError(
                "IRM exposes no trainable parameters"
            )

        for parameter in injection_parameters:
            parameter.requires_grad = True

        validate_only_injection_parameters_are_trainable(
            model_bundle.model,
            injection_parameters,
        )

        return injection_parameters
```

The validation utility must compare parameter identities and list any unexpected trainable parameter names.

Create `CausalLMTrainingTask`:

```python
class CausalLMTrainingTask(LightningModule):
    def __init__(
        self,
        model_bundle: ModelBundle,
        training_spec: TrainingSpec,
    ):
        super().__init__()

        self.language_model = model_bundle.model
        self.tokenizer = model_bundle.tokenizer
        self.injection = model_bundle.injection
        self.training_spec = training_spec
        self.trainable_injection_parameters = (
            IRMFreezePolicy().apply(model_bundle)
        )
```

Forward and training:

```python
def forward(self, **model_inputs):
    return self.language_model(**model_inputs)

def training_step(self, batch, batch_index):
    input_ids, attention_mask, labels = batch

    output = self.language_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    self.log(
        "train_loss",
        output.loss,
        on_step=True,
        on_epoch=True,
        prog_bar=True,
        sync_dist=True,
    )

    return output.loss
```

Validation must log `val_loss` and `val_perplexity`. Prediction writing belongs in a callback receiving `OutputSpec`; it must not be implemented inside the language model.

Optimizer:

```python
def configure_optimizers(self):
    optimizer = torch.optim.Adam(
        self.trainable_injection_parameters,
        lr=self.training_spec.learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=1,
        gamma=self.training_spec.learning_rate_gamma,
    )
    return [optimizer], [scheduler]
```

Preserve current state keys by delegating:

```python
def state_dict(self, *arguments, **keyword_arguments):
    return self.language_model.state_dict(
        *arguments,
        **keyword_arguments,
    )

def load_state_dict(
    self,
    state_dictionary,
    strict=True,
):
    return self.language_model.load_state_dict(
        state_dictionary,
        strict=strict,
    )
```

## Validation

- Reject a base bundle.
- Verify optimizer parameters equal handle parameters by identity.
- Run one small training step and compare base/IRM parameters before and after.
- Verify state-dictionary keys retain model-level names.
- Update training and checkpoint documentation with the additive generic task.

## Acceptance Criteria

- The generic training task has no Llama imports or layer knowledge.
- Only IRM parameters are trainable.
- Prediction/output paths are outside the language model.
- Production training remains on the legacy path until Task 9.
