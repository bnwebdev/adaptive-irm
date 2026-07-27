import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

from checkpoints import CheckpointIO
from checkpoints.validate_checkpoint_for_variant import (
    validate_checkpoint_for_variant,
)
from checkpoints.validate_loaded_checkpoint_keys import (
    validate_loaded_checkpoint_keys,
)
from model_factory import ModelVariant


class CheckpointIOTest(unittest.TestCase):
    @patch("checkpoints.checkpoint_io.torch.load")
    def test_load_accepts_wrapped_base_state_dictionary(
        self,
        load_checkpoint,
    ):
        model = Mock()
        model.load_state_dict.return_value = ([], [])
        bundle = Mock(
            model=model,
            variant=ModelVariant.BASE,
        )
        load_checkpoint.return_value = {
            "state_dict": {"model.weight": "value"},
        }

        CheckpointIO().load(bundle, Path("base.ckpt"))

        load_checkpoint.assert_called_once_with(
            Path("base.ckpt"),
            map_location="cpu",
        )
        model.load_state_dict.assert_called_once_with(
            {"model.weight": "value"},
            strict=False,
        )

    @patch("checkpoints.checkpoint_io.torch.save")
    def test_save_preserves_state_dictionary_wrapper(
        self,
        save_checkpoint,
    ):
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory)
                / "nested"
                / "model.ckpt"
            )
            model = Mock()
            model.state_dict.return_value = {
                "model.weight": "value",
            }
            bundle = Mock(model=model)

            CheckpointIO().save(bundle, checkpoint_path)

            self.assertTrue(checkpoint_path.parent.is_dir())
            save_checkpoint.assert_called_once_with(
                {
                    "state_dict": {
                        "model.weight": "value",
                    },
                },
                checkpoint_path,
            )

    def test_irm_checkpoint_requires_canonical_irm_state(self):
        with self.assertRaisesRegex(
            ValueError,
            "IRM checkpoint must contain at least one state key",
        ):
            validate_checkpoint_for_variant(
                {"model.weight": "value"},
                ModelVariant.IRM,
            )

    def test_training_can_initialize_irm_from_base_checkpoint(self):
        validate_checkpoint_for_variant(
            {"model.weight": "value"},
            ModelVariant.IRM,
            allow_base_checkpoint_for_irm=True,
        )
        validate_loaded_checkpoint_keys(
            ModelVariant.IRM,
            ["model.irm.network.0.weight"],
            [],
            allow_base_checkpoint_for_irm=True,
        )

    def test_base_checkpoint_rejects_irm_state(self):
        with self.assertRaisesRegex(
            ValueError,
            "Base checkpoint must not contain IRM state keys",
        ):
            validate_checkpoint_for_variant(
                {"model.irm.network.0.weight": "value"},
                ModelVariant.BASE,
            )

    def test_irm_load_allows_legacy_layer_aliases(self):
        validate_loaded_checkpoint_keys(
            ModelVariant.IRM,
            [],
            ["model.layers.1.irm.network.0.weight"],
        )

    def test_loaded_checkpoint_reports_invalid_keys(self):
        with self.assertRaisesRegex(
            ValueError,
            "missing keys: model.weight; unexpected keys: old.weight",
        ):
            validate_loaded_checkpoint_keys(
                ModelVariant.BASE,
                ["model.weight"],
                ["old.weight"],
            )


if __name__ == "__main__":
    unittest.main()
