import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from transformers import BatchEncoding

from configuration import InferenceSpec
from inference import InferenceRunner
from model_factory import ModelVariant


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

    def test_generate_supports_base_mode(self):
        bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )

        results = InferenceRunner().generate(
            bundle,
            ("same prompt",),
            self.inference_spec,
            self.device,
        )

        self.assertEqual(results[0].variant, ModelVariant.BASE)
        self.assertEqual(results[0].prompt, "same prompt")
        self.assertEqual(results[0].generated_text, "base text")
        self.assertEqual(results[0].generated_token_ids, [1, 2, 3])
        self.assertIsNone(results[0].injection_diagnostics)
        bundle.tokenizer.assert_called_once_with(
            "same prompt",
            return_tensors="pt",
        )
        bundle.tokenizer.decode.assert_called_once_with(
            [1, 2, 3],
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

    def test_generate_supports_irm_mode_and_diagnostics(self):
        bundle = self.create_bundle(
            ModelVariant.IRM,
            "irm text",
        )
        bundle.injection = Mock()
        bundle.injection.diagnostics.return_value = {
            "enabled": True,
        }

        results = InferenceRunner().generate(
            bundle,
            ("same prompt",),
            self.inference_spec,
            self.device,
        )

        self.assertEqual(results[0].variant, ModelVariant.IRM)
        self.assertEqual(
            results[0].injection_diagnostics,
            {"enabled": True},
        )

    def test_generate_accepts_exact_maximum_sequence_length(self):
        bundle = self.create_bundle(
            ModelVariant.BASE,
            "base text",
        )
        bundle.maximum_sequence_length = 9

        InferenceRunner().generate(
            bundle,
            ("same prompt",),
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
                ("same prompt",),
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
            ("same prompt",),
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
                ("prompt",),
                self.inference_spec,
                self.device,
            )

    @staticmethod
    def create_bundle(variant, decoded_text):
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
        return SimpleNamespace(
            model=model,
            tokenizer=tokenizer,
            profile=SimpleNamespace(
                provider="gpt2",
                name="gpt2_base",
            ),
            variant=variant,
            maximum_sequence_length=9,
            injection=None,
        )


if __name__ == "__main__":
    unittest.main()
