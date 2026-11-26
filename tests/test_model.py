import unittest

import torch

from llm_experiment.model import ByteLanguageModel, ModelConfig


class ModelTests(unittest.TestCase):
    def test_forward_and_loss_shapes(self) -> None:
        config = ModelConfig(
            vocab_size=256,
            block_size=16,
            n_layer=2,
            n_head=4,
            n_embd=32,
            dropout=0.0,
        )
        model = ByteLanguageModel(config)
        tokens = torch.randint(0, 256, (2, 16))
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 16, 256))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_rejects_invalid_head_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(n_embd=30, n_head=4)


if __name__ == "__main__":
    unittest.main()
