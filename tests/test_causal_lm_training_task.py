import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import torch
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
