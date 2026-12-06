import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from c3pdar.models.builder import load_model


class LoadModelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = {"model": {"type": "resnet"}}
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(self.config))
        self.state = torch.nn.Linear(3, 2).state_dict()
        self.factory = patch("c3pdar.models.builder.build_model", side_effect=lambda *a, **k: torch.nn.Linear(3, 2))
        self.build = self.factory.start()
        self.addCleanup(self.factory.stop)

    def check_model(self, model):
        self.assertFalse(model.training)
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        for key, tensor in self.state.items():
            torch.testing.assert_close(model.state_dict()[key], tensor)
        self.build.assert_called_once_with(self.config["model"], pretrained=False)

    def test_published_weights_with_yaml_config(self):
        path = self.root / "weights.pth"
        torch.save(self.state, path)
        model, config, step = load_model(path, config=self.config_path)
        self.check_model(model)
        self.assertEqual(config, self.config)
        self.assertIsNone(step)

    def test_published_weights_with_config_mapping(self):
        path = self.root / "weights.pth"
        torch.save(self.state, path)
        model, _, step = load_model(path, config=self.config)
        self.check_model(model)
        self.assertIsNone(step)

    def test_run_checkpoint_discovers_config(self):
        path = self.root / "checkpoints/step_12.ckpt"
        path.parent.mkdir()
        torch.save({"state_dict": {f"model.{k}": v for k, v in self.state.items()},
                    "global_step": 12, "optimizer_states": []}, path)
        model, config, step = load_model(path)
        self.check_model(model)
        self.assertEqual(config, self.config)
        self.assertEqual(step, 12)

    def test_unexpected_keys_are_rejected(self):
        path = self.root / "weights.pth"
        torch.save({**self.state, "unexpected": torch.zeros(1)}, path)
        with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
            load_model(path, config=self.config)

    def test_incompatible_shapes_are_rejected(self):
        path = self.root / "weights.pth"
        torch.save(torch.nn.Linear(4, 2).state_dict(), path)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            load_model(path, config=self.config)


if __name__ == "__main__":
    unittest.main()
