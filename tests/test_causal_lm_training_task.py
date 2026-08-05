import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import torch
import torch.nn.functional as functional
from transformers import GPT2Config
from transformers import GPT2LMHeadModel
from transformers import LlamaConfig
from transformers import LlamaForCausalLM

from configuration import IRMSpec
from configuration import OutputSpec
from configuration import TrainingSpec
from model_factory import GPT2Provider
from model_factory import LlamaProvider
from model_factory import ModelBundle
from model_factory import ModelVariant
from model_profiles import ResolvedModelProfile
from training import CausalLMTrainingTask
from training import IRMFreezePolicy
from training import ValidationPredictionWriter
from training.training_constants import (
    VALIDATION_PREDICTIONS_FILE_NAME,
)


class CausalLMTrainingTaskTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.profile = ResolvedModelProfile(
            provider="llama",
            name="tiny",
            model_id="unused",
            tokenizer_id="unused",
            architecture_overrides={
                "hidden_size": 8,
                "num_hidden_layers": 2,
                "max_position_embeddings": 16,
            },
        )
        self.tokenizer = Mock(name="tokenizer")
        self.training_spec = TrainingSpec(
            learning_rate=0.1,
            learning_rate_gamma=0.5,
        )

    def create_model(self) -> LlamaForCausalLM:
        configuration = LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=16,
            attention_dropout=0.0,
        )
        return LlamaForCausalLM(configuration)

    def create_bundle(
        self,
        variant: ModelVariant = ModelVariant.IRM,
        signal_dimension: int = 0,
    ) -> ModelBundle:
        model = self.create_model()
        injection = None

        if variant == ModelVariant.IRM:
            injection = LlamaProvider(Mock()).attach_irm(
                model,
                self.profile,
                IRMSpec(
                    source_layer=0,
                    target_layers=(1,),
                    size_modifier=1,
                    signal_dimension=signal_dimension,
                ),
            )

        return ModelBundle(
            model=model,
            tokenizer=self.tokenizer,
            profile=self.profile,
            variant=variant,
            maximum_sequence_length=16,
            injection=injection,
        )

    def create_batch(self):
        input_ids = torch.tensor(
            [
                [1, 2, 3, 4],
                [5, 6, 7, 8],
            ]
        )
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        return input_ids, attention_mask, labels

    def create_adaptive_batch(self):
        input_ids, attention_mask, labels = self.create_batch()
        context_signals = torch.tensor(
            [[0.2, 0.8], [0.9, 0.1]],
            dtype=torch.float32,
        )
        return input_ids, attention_mask, labels, context_signals

    def test_freeze_policy_rejects_base_bundle(self):
        with self.assertRaisesRegex(
            ValueError,
            "^IRM training requires an IRM model bundle$",
        ):
            IRMFreezePolicy().apply(
                self.create_bundle(ModelVariant.BASE)
            )

    def test_optimizer_contains_exact_injection_parameters(self):
        model_bundle = self.create_bundle()
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )

        optimizers, schedulers = (
            training_task.configure_optimizers()
        )
        optimizer_parameters = [
            parameter
            for parameter_group in optimizers[0].param_groups
            for parameter in parameter_group["params"]
        ]

        self.assertEqual(
            [id(parameter) for parameter in optimizer_parameters],
            [
                id(parameter)
                for parameter in model_bundle.injection.parameters()
            ],
        )
        self.assertEqual(
            schedulers[0].gamma,
            self.training_spec.learning_rate_gamma,
        )

    def test_gpt2_freeze_policy_and_optimizer_select_only_irm_parameters(
        self,
    ):
        profile = ResolvedModelProfile(
            provider="gpt2",
            name="tiny",
            model_id="unused",
            tokenizer_id="unused",
            architecture_overrides={
                "hidden_size": 8,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
                "vocab_size": 32,
            },
        )
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=32,
                n_positions=16,
                n_embd=8,
                n_layer=2,
                n_head=2,
            )
        )
        injection = GPT2Provider(Mock()).attach_irm(
            model,
            profile,
            IRMSpec(
                source_layer=0,
                target_layers=(1,),
                size_modifier=1,
            ),
        )
        model_bundle = ModelBundle(
            model=model,
            tokenizer=self.tokenizer,
            profile=profile,
            variant=ModelVariant.IRM,
            maximum_sequence_length=16,
            injection=injection,
        )

        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )
        injection_parameter_identifiers = {
            id(parameter)
            for parameter in injection.parameters()
        }
        base_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in injection_parameter_identifiers
        ]
        optimizers, _ = training_task.configure_optimizers()
        optimizer_parameters = [
            parameter
            for parameter_group in optimizers[0].param_groups
            for parameter in parameter_group["params"]
        ]

        self.assertTrue(base_parameters)
        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter in base_parameters
            )
        )
        self.assertTrue(
            all(
                parameter.requires_grad
                for parameter in injection.parameters()
            )
        )
        self.assertEqual(
            [id(parameter) for parameter in optimizer_parameters],
            [
                id(parameter)
                for parameter in injection.parameters()
            ],
        )

    def test_gpt2_applies_one_causal_shift_to_unshifted_labels(self):
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=32,
                n_positions=8,
                n_embd=8,
                n_layer=1,
                n_head=2,
            )
        )
        model.eval()
        input_ids = torch.tensor([[1, 2, 3, 4]])

        with torch.no_grad():
            output = model(input_ids=input_ids, labels=input_ids.clone())

        one_shift_loss = functional.cross_entropy(
            output.logits[:, :-1, :].reshape(-1, 32),
            input_ids[:, 1:].reshape(-1),
        )
        two_shift_loss = functional.cross_entropy(
            output.logits[:, :-2, :].reshape(-1, 32),
            input_ids[:, 2:].reshape(-1),
        )

        torch.testing.assert_close(output.loss, one_shift_loss)
        self.assertFalse(torch.isclose(output.loss, two_shift_loss))

    def test_gpt2_loss_ignores_padded_input_positions(self):
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=32,
                n_positions=8,
                n_embd=8,
                n_layer=1,
                n_head=2,
            )
        )
        model.eval()
        labels = torch.tensor([[1, 2, 3, -100, -100]])
        first_input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        second_input_ids = torch.tensor([[1, 2, 3, 20, 21]])

        with torch.no_grad():
            first_loss = model(
                input_ids=first_input_ids,
                labels=labels,
            ).loss
            second_loss = model(
                input_ids=second_input_ids,
                labels=labels,
            ).loss

        torch.testing.assert_close(first_loss, second_loss)

    def test_one_training_step_updates_only_injection_parameters(self):
        model_bundle = self.create_bundle()
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )
        injection_parameter_identifiers = {
            id(parameter)
            for parameter in model_bundle.injection.parameters()
        }
        base_parameters_before = {
            parameter_name: parameter.detach().clone()
            for parameter_name, parameter
            in model_bundle.model.named_parameters()
            if id(parameter) not in injection_parameter_identifiers
        }
        injection_parameters_before = [
            parameter.detach().clone()
            for parameter in model_bundle.injection.parameters()
        ]
        optimizers, _ = training_task.configure_optimizers()
        optimizer = optimizers[0]

        optimizer.zero_grad()
        with patch.object(training_task, "log"):
            loss = training_task.training_step(
                self.create_batch(),
                batch_index=0,
            )
        loss.backward()
        optimizer.step()

        for parameter_name, parameter_before in (
            base_parameters_before.items()
        ):
            torch.testing.assert_close(
                model_bundle.model.get_parameter(parameter_name),
                parameter_before,
                rtol=0,
                atol=0,
            )

        self.assertTrue(
            any(
                not torch.equal(parameter, parameter_before)
                for parameter, parameter_before in zip(
                    model_bundle.injection.parameters(),
                    injection_parameters_before,
                )
            )
        )

    def test_ordinary_training_and_validation_scope_none(self):
        model_bundle = self.create_bundle()
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )

        with patch.object(
            model_bundle.injection.module,
            "bind_context_signals",
            wraps=model_bundle.injection.module.bind_context_signals,
        ) as bind_context_signals:
            with patch.object(training_task, "log"):
                training_task.training_step(
                    self.create_batch(),
                    batch_index=0,
                )
                training_task.validation_step(
                    self.create_batch(),
                    batch_index=0,
                )

        self.assertEqual(
            [call.args[0] for call in bind_context_signals.call_args_list],
            [None, None],
        )
        self.assertIsNone(
            model_bundle.injection.diagnostics()["context_signals"]
        )

    def test_adaptive_training_and_validation_scope_exact_batch(self):
        model_bundle = self.create_bundle(signal_dimension=2)
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )
        adaptive_batch = self.create_adaptive_batch()
        context_signals = adaptive_batch[3]

        with patch.object(
            model_bundle.injection.module,
            "bind_context_signals",
            wraps=model_bundle.injection.module.bind_context_signals,
        ) as bind_context_signals:
            with patch.object(training_task, "log"):
                training_task.training_step(
                    adaptive_batch,
                    batch_index=0,
                )
                training_task.validation_step(
                    adaptive_batch,
                    batch_index=0,
                )

        self.assertEqual(bind_context_signals.call_count, 2)
        self.assertIs(
            bind_context_signals.call_args_list[0].args[0],
            context_signals,
        )
        self.assertIs(
            bind_context_signals.call_args_list[1].args[0],
            context_signals,
        )
        self.assertIsNone(
            model_bundle.injection.diagnostics()["context_signals"]
        )

    def test_adaptive_optimizer_updates_signal_connected_weights_only(self):
        model_bundle = self.create_bundle(signal_dimension=2)
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )
        for parameter in model_bundle.injection.parameters():
            torch.nn.init.constant_(parameter, 0.05)

        injection_parameter_identifiers = {
            id(parameter)
            for parameter in model_bundle.injection.parameters()
        }
        base_parameters_before = {
            parameter_name: parameter.detach().clone()
            for parameter_name, parameter
            in model_bundle.model.named_parameters()
            if id(parameter) not in injection_parameter_identifiers
        }
        first_linear_weight = (
            model_bundle.injection.module.network[0].weight
        )
        signal_weights_before = first_linear_weight[
            :, self.profile.hidden_size:
        ].detach().clone()
        optimizers, _ = training_task.configure_optimizers()
        optimizer = optimizers[0]

        optimizer.zero_grad()
        with patch.object(training_task, "log"):
            loss = training_task.training_step(
                self.create_adaptive_batch(),
                batch_index=0,
            )
        loss.backward()

        signal_weight_gradients = first_linear_weight.grad[
            :, self.profile.hidden_size:
        ]
        self.assertGreater(
            torch.count_nonzero(signal_weight_gradients).item(),
            0,
        )
        optimizer.step()

        self.assertFalse(
            torch.equal(
                first_linear_weight[:, self.profile.hidden_size:],
                signal_weights_before,
            )
        )
        for parameter_name, parameter_before in (
            base_parameters_before.items()
        ):
            torch.testing.assert_close(
                model_bundle.model.get_parameter(parameter_name),
                parameter_before,
                rtol=0,
                atol=0,
            )

    def test_counterfactual_rows_reach_irm_with_distinct_signals(self):
        model_bundle = self.create_bundle(signal_dimension=2)
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )
        for parameter in model_bundle.injection.parameters():
            torch.nn.init.constant_(parameter, 0.05)
        input_ids, attention_mask, labels = self.create_batch()
        input_ids[1] = input_ids[0]
        attention_mask[1] = attention_mask[0]
        labels[1] = labels[0]
        context_signals = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0]],
            dtype=torch.float32,
        )
        observed_context_signals = []
        original_compute = model_bundle.injection.module.compute

        def observe_compute(source_hidden_states):
            observed_context_signals.append(
                model_bundle.injection.diagnostics()[
                    "context_signals"
                ].detach().clone()
            )
            original_compute(source_hidden_states)

        with (
            patch.object(
                model_bundle.injection.module,
                "compute",
                side_effect=observe_compute,
            ),
            patch.object(training_task, "log"),
        ):
            training_task.training_step(
                (
                    input_ids,
                    attention_mask,
                    labels,
                    context_signals,
                ),
                batch_index=0,
            )

        torch.testing.assert_close(
            observed_context_signals[0],
            context_signals,
        )
        latest_deltas = model_bundle.injection.diagnostics()[
            "latest_deltas"
        ]
        self.assertFalse(
            torch.equal(latest_deltas[0], latest_deltas[1])
        )

    def test_signal_scope_clears_when_model_forward_raises(self):
        model_bundle = self.create_bundle(signal_dimension=2)
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )

        with (
            patch.object(
                training_task.language_model,
                "forward",
                side_effect=RuntimeError("forward failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "forward failure"),
        ):
            training_task.training_step(
                self.create_adaptive_batch(),
                batch_index=0,
            )

        self.assertIsNone(
            model_bundle.injection.diagnostics()["context_signals"]
        )

    def test_training_step_rejects_unexpected_batch_arity(self):
        training_task = CausalLMTrainingTask(
            self.create_bundle(),
            self.training_spec,
        )

        with self.assertRaisesRegex(
            ValueError,
            "either 3 tensors.*or 4 tensors",
        ):
            training_task.training_step(
                self.create_batch()[:2],
                batch_index=0,
            )

    def test_adaptive_training_rejects_missing_signal_batch(self):
        model_bundle = self.create_bundle(signal_dimension=2)
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "requires context signals for the current operation",
        ):
            training_task.training_step(
                self.create_batch(),
                batch_index=0,
            )
        self.assertIsNone(
            model_bundle.injection.diagnostics()["context_signals"]
        )

    def test_zero_signal_training_rejects_nonempty_signal_batch(self):
        model_bundle = self.create_bundle()
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )

        with self.assertRaisesRegex(
            ValueError,
            "context signal dimension must be 0",
        ):
            training_task.training_step(
                self.create_adaptive_batch(),
                batch_index=0,
            )
        self.assertIsNone(
            model_bundle.injection.diagnostics()["context_signals"]
        )

    def test_validation_logs_metrics_and_state_keys_are_model_level(self):
        model_bundle = self.create_bundle()
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )

        with patch.object(training_task, "log") as log_metric:
            output = training_task.validation_step(
                self.create_batch(),
                batch_index=0,
            )

        self.assertEqual(
            [call.args[0] for call in log_metric.call_args_list],
            ["val_loss", "val_perplexity"],
        )
        self.assertEqual(
            set(training_task.state_dict()),
            set(model_bundle.model.state_dict()),
        )
        self.assertFalse(
            any(
                key.startswith("language_model.")
                for key in training_task.state_dict()
            )
        )
        self.assertEqual(
            output["prediction_token_ids"].shape,
            self.create_batch()[0].shape,
        )

    def test_prediction_callback_owns_output_path_and_writing(self):
        model_bundle = self.create_bundle()
        training_task = CausalLMTrainingTask(
            model_bundle,
            self.training_spec,
        )
        self.tokenizer.batch_decode.return_value = [
            "first prediction",
            "second prediction",
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_spec = OutputSpec(
                root_directory=Path(temporary_directory),
                experiment_name="tiny-training",
            )
            callback = ValidationPredictionWriter(output_spec)
            trainer = Mock(current_epoch=3)

            callback.on_validation_batch_end(
                trainer=trainer,
                lightning_module=training_task,
                outputs={
                    "prediction_token_ids": torch.tensor(
                        [[1, 2], [3, 4]]
                    )
                },
                batch=self.create_batch(),
                batch_index=0,
            )
            callback.on_validation_epoch_end(
                trainer=trainer,
                lightning_module=training_task,
            )

            output_path = (
                output_spec.root_directory
                / VALIDATION_PREDICTIONS_FILE_NAME
            )
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                (
                    "3: first prediction\n"
                    "3: second prediction\n"
                ),
            )


if __name__ == "__main__":
    unittest.main()
