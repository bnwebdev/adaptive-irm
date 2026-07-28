import unittest
from pathlib import Path

from model_profiles import GPT2ProfileResolver
from model_profiles import UnknownModelProfileError


class GPT2ProfileResolverTest(unittest.TestCase):
    def setUp(self):
        self.resolver = GPT2ProfileResolver(
            Path("configs/model_profiles/gpt2.yaml")
        )

    def test_resolves_gpt2_base_profile(self):
        profile = self.resolver.resolve("gpt2_base")

        self.assertEqual(profile.provider, "gpt2")
        self.assertEqual(profile.name, "gpt2_base")
        self.assertEqual(profile.model_id, "openai-community/gpt2")
        self.assertEqual(profile.tokenizer_id, "openai-community/gpt2")
        self.assertEqual(profile.hidden_size, 768)
        self.assertEqual(profile.number_of_hidden_layers, 12)
        self.assertEqual(profile.maximum_sequence_length, 1024)
        self.assertEqual(
            profile.architecture_overrides,
            {
                "hidden_size": 768,
                "num_hidden_layers": 12,
                "num_attention_heads": 12,
                "max_position_embeddings": 1024,
                "vocab_size": 50257,
            },
        )

    def test_unknown_profile_error_lists_available_names(self):
        with self.assertRaises(UnknownModelProfileError) as raised_error:
            self.resolver.resolve("missing")

        self.assertEqual(
            str(raised_error.exception),
            "Unknown GPT-2 profile 'missing'. "
            "Available profiles: gpt2_base",
        )


if __name__ == "__main__":
    unittest.main()
