import unittest
from types import SimpleNamespace
from unittest.mock import call
from unittest.mock import Mock
from unittest.mock import patch

import torch
from transformers import BatchEncoding
from transformers import GPT2Config
from transformers import GPT2LMHeadModel

from configuration import GenerationRequest
from configuration import InferenceSpec
from configuration import IRMSpec
from injection import FeedForwardIRM
from injection import InjectionHandle
from inference import InferenceRunner
from model_factory import GPT2Provider
from model_factory import ModelBundle
from model_factory import ModelVariant
from model_profiles import ResolvedModelProfile


class InferenceRunnerTest(unittest.TestCase):
    def setUp(self):
        self.inference_spec = InferenceSpec(
            max_new_tokens=7,
            do_sample=False,
            temperature=None,
            top_p=0.8,
            repetition_penalty=None,
            prompts=("configured prompt",),
        )
        self.device = torch.device("cpu")
        self.requests = (GenerationRequest("same prompt"),)

    def test_generate_supports_base_mode(self):
        bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )

        results = InferenceRunner().generate(
            bundle,
            self.requests,
            self.inference_spec,
            self.device,
        )

        self.assertEqual(results[0].variant, ModelVariant.BASE)
        self.assertEqual(results[0].prompt, "same prompt")
        self.assertEqual(results[0].generated_text, "base text")
        self.assertEqual(results[0].generated_token_ids, [3])
        self.assertIsNone(results[0].injection_diagnostics)
        bundle.tokenizer.assert_called_once_with(
            "same prompt",
            return_tensors="pt",
        )
        bundle.tokenizer.decode.assert_called_once_with(
            [3],
            skip_special_tokens=True,
        )
        generation_arguments = (
            bundle.model.generate.call_args.kwargs
        )
        torch.testing.assert_close(
            generation_arguments.pop("input_ids"),
            torch.tensor([[1, 2]]),
        )
        self.assertEqual(
            generation_arguments,
            {
                "max_new_tokens": 7,
                "do_sample": False,
                "top_p": 0.8,
                "pad_token_id": 2,
            },
        )

    def test_generate_reports_completed_request_progress(self):
        bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )
        progress_callback = Mock()

        InferenceRunner().generate(
            bundle,
            (
                GenerationRequest("first"),
                GenerationRequest("second"),
            ),
            self.inference_spec,
            self.device,
            progress_callback,
        )

        self.assertEqual(
            progress_callback.call_args_list,
            [
                call(ModelVariant.BASE, 1, 2),
                call(ModelVariant.BASE, 2, 2),
            ],
        )

    def test_generate_supports_irm_mode_and_diagnostics(self):
        bundle = self.create_bundle(
            ModelVariant.IRM,
            "irm text",
        )
        results = InferenceRunner().generate(
            bundle,
            self.requests,
            self.inference_spec,
            self.device,
        )

        self.assertEqual(results[0].variant, ModelVariant.IRM)
        self.assertEqual(
            results[0].injection_diagnostics,
            {
                "latest_deltas": None,
                "context_signals": None,
                "latest_layer_diagnostics": {0: None},
            },
        )

    def test_generate_accepts_exact_maximum_sequence_length(self):
        bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )
        bundle.maximum_sequence_length = 9

        InferenceRunner().generate(
            bundle,
            self.requests,
            self.inference_spec,
            self.device,
        )

        bundle.model.generate.assert_called_once()

    def test_generate_rejects_total_above_maximum_sequence_length(self):
        bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )
        bundle.maximum_sequence_length = 8

        with self.assertRaisesRegex(
            ValueError,
            "Inference prompt has 2 tokens and requests 7 new tokens, "
            "for a total of 9; maximum sequence length is 8",
        ):
            InferenceRunner().generate(
                bundle,
                self.requests,
                self.inference_spec,
                self.device,
            )

        bundle.model.generate.assert_not_called()

    def test_compare_uses_identical_generation_arguments(self):
        base_bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )
        irm_bundle = self.create_bundle(
            ModelVariant.IRM,
            "irm text",
        )

        comparisons = InferenceRunner().compare(
            base_bundle,
            irm_bundle,
            self.requests,
            self.inference_spec,
            self.device,
        )

        self.assertEqual(
            comparisons[0].base_result.generated_text,
            "base text",
        )
        self.assertEqual(
            comparisons[0].irm_result.generated_text,
            "irm text",
        )
        base_generation_arguments = (
            base_bundle.model.generate.call_args.kwargs
        )
        irm_generation_arguments = (
            irm_bundle.model.generate.call_args.kwargs
        )
        self.assertEqual(
            set(base_generation_arguments),
            set(irm_generation_arguments),
        )
        for argument_name in (
            "max_new_tokens",
            "do_sample",
            "top_p",
            "pad_token_id",
        ):
            self.assertEqual(
                base_generation_arguments[argument_name],
                irm_generation_arguments[argument_name],
            )
        torch.testing.assert_close(
            base_generation_arguments["input_ids"],
            irm_generation_arguments["input_ids"],
        )

    def test_compare_rejects_different_profiles(self):
        base_bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )
        irm_bundle = self.create_bundle(
            ModelVariant.IRM,
            "irm text",
        )
        irm_bundle.profile = SimpleNamespace(name="other")

        with self.assertRaisesRegex(
            ValueError,
            "Base and IRM comparison requires the same profile",
        ):
            InferenceRunner().compare(
                base_bundle,
                irm_bundle,
                (GenerationRequest("prompt"),),
                self.inference_spec,
                self.device,
            )

    def test_adaptive_requests_bind_each_vector_sequentially(self):
        bundle = self.create_bundle(
            ModelVariant.IRM,
            "irm text",
            signal_dimension=2,
        )
        requests = (
            GenerationRequest("first", (0.2, 0.8)),
            GenerationRequest("second", (0.9, 0.1)),
        )

        with patch.object(
            bundle.injection.module,
            "bind_context_signals",
            wraps=bundle.injection.module.bind_context_signals,
        ) as bind_context_signals:
            results = InferenceRunner().generate(
                bundle,
                requests,
                self.inference_spec,
                self.device,
            )

        self.assertEqual([result.prompt for result in results], ["first", "second"])
        self.assertEqual(bind_context_signals.call_count, 2)
        torch.testing.assert_close(
            bind_context_signals.call_args_list[0].args[0],
            torch.tensor([[0.2, 0.8]]),
        )
        torch.testing.assert_close(
            bind_context_signals.call_args_list[1].args[0],
            torch.tensor([[0.9, 0.1]]),
        )
        self.assertIsNone(
            bundle.injection.diagnostics()["context_signals"]
        )

    def test_adaptive_generation_failure_clears_context(self):
        bundle = self.create_bundle(
            ModelVariant.IRM,
            "irm text",
            signal_dimension=2,
        )
        bundle.model.generate.side_effect = RuntimeError(
            "generation failure"
        )

        with self.assertRaisesRegex(RuntimeError, "generation failure"):
            InferenceRunner().generate(
                bundle,
                (GenerationRequest("prompt", (0.2, 0.8)),),
                self.inference_spec,
                self.device,
            )

        self.assertIsNone(
            bundle.injection.diagnostics()["context_signals"]
        )

    def test_base_generation_rejects_nonempty_context_signals(self):
        bundle = self.create_bundle(ModelVariant.BASE, "base text")

        with self.assertRaisesRegex(
            ValueError,
            "inference request 0 signals must contain exactly 0 values",
        ):
            InferenceRunner().generate(
                bundle,
                (GenerationRequest("prompt", (0.5,)),),
                self.inference_spec,
                self.device,
            )

        bundle.model.generate.assert_not_called()

    def test_compare_delivers_signals_only_to_irm_branch(self):
        base_bundle = self.create_bundle(ModelVariant.BASE, "base text")
        irm_bundle = self.create_bundle(
            ModelVariant.IRM,
            "irm text",
            signal_dimension=2,
        )
        request = GenerationRequest("same prompt", (0.2, 0.8))

        with patch.object(
            irm_bundle.injection.module,
            "bind_context_signals",
            wraps=irm_bundle.injection.module.bind_context_signals,
        ) as bind_context_signals:
            comparisons = InferenceRunner().compare(
                base_bundle,
                irm_bundle,
                (request,),
                self.inference_spec,
                self.device,
            )

        self.assertEqual(comparisons[0].prompt, request.prompt)
        torch.testing.assert_close(
            bind_context_signals.call_args.args[0],
            torch.tensor([[0.2, 0.8]]),
        )
        self.assertIsNone(base_bundle.injection)
        torch.testing.assert_close(
            base_bundle.model.generate.call_args.kwargs["input_ids"],
            irm_bundle.model.generate.call_args.kwargs["input_ids"],
        )

    def test_cached_generation_keeps_signals_across_internal_forwards(self):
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
                eos_token_id=31,
                pad_token_id=31,
            )
        )
        injection = GPT2Provider(Mock()).attach_irm(
            model,
            profile,
            IRMSpec(
                source_layer=0,
                target_layers=(1,),
                size_modifier=1,
                signal_dimension=2,
            ),
        )
        tokenizer = Mock(pad_token_id=31)
        tokenizer.return_value = BatchEncoding(
            {"input_ids": torch.tensor([[1, 2, 3]])}
        )
        tokenizer.decode.return_value = "generated"
        bundle = ModelBundle(
            model=model,
            tokenizer=tokenizer,
            profile=profile,
            variant=ModelVariant.IRM,
            maximum_sequence_length=16,
            injection=injection,
        )
        observed_context_signals = []
        original_compute = injection.module.compute
        original_generate = model.generate
        generation_count = 0

        def observe_compute(source_hidden_states):
            observed_context_signals.append(
                injection.diagnostics()["context_signals"].detach().clone()
            )
            original_compute(source_hidden_states)

        def generate_with_second_request_disabled(**arguments):
            nonlocal generation_count
            generation_count += 1
            if generation_count == 2:
                injection.disable()
            return original_generate(**arguments)

        with patch.object(
            injection.module,
            "compute",
            side_effect=observe_compute,
        ), patch.object(
            model,
            "generate",
            side_effect=generate_with_second_request_disabled,
        ):
            results = InferenceRunner().generate(
                bundle,
                (
                    GenerationRequest("first", (0.3, 0.7)),
                    GenerationRequest("second", (0.8, 0.2)),
                ),
                InferenceSpec(max_new_tokens=2, do_sample=False),
                self.device,
            )

        self.assertGreaterEqual(len(observed_context_signals), 4)
        self.assertTrue(
            any(
                torch.equal(
                    observed_signals,
                    torch.tensor([[0.3, 0.7]]),
                )
                for observed_signals in observed_context_signals
            )
        )
        self.assertTrue(
            any(
                torch.equal(
                    observed_signals,
                    torch.tensor([[0.8, 0.2]]),
                )
                for observed_signals in observed_context_signals
            )
        )
        self.assertIsNotNone(
            results[0].injection_diagnostics[
                "latest_layer_diagnostics"
            ][1]
        )
        self.assertIsNone(
            results[1].injection_diagnostics[
                "latest_layer_diagnostics"
            ][1]
        )
        self.assertIsNone(injection.diagnostics()["context_signals"])

    @staticmethod
    def create_bundle(
        variant,
        decoded_text,
        signal_dimension=0,
    ):
        model = Mock()
        model.generate.return_value = torch.tensor([[1, 2, 3]])
        tokenizer = Mock()
        tokenizer.pad_token_id = 2
        tokenizer.return_value = BatchEncoding(
            {
                "input_ids": torch.tensor([[1, 2]]),
            }
        )
        tokenizer.decode.return_value = decoded_text
        injection = None
        if variant == ModelVariant.IRM:
            injection = InjectionHandle(
                FeedForwardIRM(
                    hidden_size=2,
                    target_layers=[0],
                    size_modifier=1,
                    signal_dimension=signal_dimension,
                )
            )
        return SimpleNamespace(
            model=model,
            tokenizer=tokenizer,
            profile=SimpleNamespace(
                provider="gpt2",
                name="gpt2_base",
            ),
            variant=variant,
            maximum_sequence_length=9,
            injection=injection,
        )


if __name__ == "__main__":
    unittest.main()
