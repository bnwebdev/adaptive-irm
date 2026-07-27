import unittest
from pathlib import Path

from model_profiles import LlamaProfileResolver
from model_profiles import UnknownModelProfileError


class LlamaProfileResolverTest(unittest.TestCase):
    def setUp(self):
        self.resolver = LlamaProfileResolver(
            Path("configs/model_profiles/llama.yaml")
        )

    def assert_architecture_overrides(
        self,
        profile_name,
        expected_architecture_overrides,
    ):
        profile = self.resolver.resolve(profile_name)

        self.assertEqual(
            profile.architecture_overrides,
            expected_architecture_overrides,
        )

    def test_resolves_7b_chat_profile(self):
        profile = self.resolver.resolve("llama2_7b_chat")

        self.assertEqual(profile.provider, "llama")
        self.assertEqual(profile.hidden_size, 4096)
        self.assertEqual(profile.number_of_hidden_layers, 32)
        self.assertEqual(profile.maximum_sequence_length, 128)
        self.assert_architecture_overrides(
            "llama2_7b_chat",
            {
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "max_position_embeddings": 128,
                "vocab_size": 32000,
            },
        )

    def test_resolves_13b_chat_profile(self):
        profile = self.resolver.resolve("llama2_13b_chat")

        self.assertEqual(profile.provider, "llama")
        self.assertEqual(profile.hidden_size, 5120)
        self.assertEqual(profile.number_of_hidden_layers, 40)
        self.assertEqual(profile.maximum_sequence_length, 128)
        self.assert_architecture_overrides(
            "llama2_13b_chat",
            {
                "hidden_size": 5120,
                "intermediate_size": 13824,
                "num_hidden_layers": 40,
                "num_attention_heads": 40,
                "num_key_value_heads": 40,
                "max_position_embeddings": 128,
                "vocab_size": 32000,
            },
        )

    def test_unknown_profile_error_lists_available_names(self):
        with self.assertRaises(UnknownModelProfileError) as raised_error:
            self.resolver.resolve("missing")

        self.assertEqual(
            str(raised_error.exception),
            "Unknown Llama profile 'missing'. Available profiles: "
            "llama2_13b_chat, llama2_7b_chat",
        )


if __name__ == "__main__":
    unittest.main()
