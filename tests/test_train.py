import unittest

import torch

from llm_experiment.model import ByteLanguageModel, ModelConfig
from llm_experiment.train import (
    checkpoint_global_step,
    optimizer_state_by_name,
    restore_optimizer_state_by_name,
)


class TrainingContinuationTests(unittest.TestCase):
    def _model(self, layers: int) -> ByteLanguageModel:
        return ByteLanguageModel(
            ModelConfig(
                vocab_size=256,
                block_size=8,
                n_layer=layers,
                n_head=2,
                n_embd=8,
                dropout=0.0,
            )
        )

    def test_adamw_state_restores_by_name_when_architecture_grows(self) -> None:
        torch.manual_seed(7)
        previous_model = self._model(layers=1)
        previous_optimizer = torch.optim.AdamW(previous_model.parameters(), lr=3e-4)
        tokens = torch.randint(0, 256, (2, 8))
        _, loss = previous_model(tokens, tokens)
        self.assertIsNotNone(loss)
        loss.backward()
        previous_optimizer.step()

        saved_state = optimizer_state_by_name(previous_model, previous_optimizer)
        next_model = self._model(layers=2)
        next_optimizer = torch.optim.AdamW(next_model.parameters(), lr=3e-4)
        restored = restore_optimizer_state_by_name(next_model, next_optimizer, saved_state)

        next_parameters = dict(next_model.named_parameters())
        self.assertGreater(restored, 0)
        self.assertEqual(restored, len(saved_state))
        for name, state in saved_state.items():
            self.assertIn(name, next_parameters)
            self.assertIn(next_parameters[name], next_optimizer.state)
            self.assertIn("exp_avg", next_optimizer.state[next_parameters[name]])
            self.assertTrue(
                torch.equal(
                    state["exp_avg"],
                    next_optimizer.state[next_parameters[name]]["exp_avg"],
                )
            )

    def test_global_step_reads_new_and_legacy_checkpoint_metadata(self) -> None:
        self.assertEqual(
            checkpoint_global_step({"training": {"global_step": 1200, "steps": 500}}),
            1200,
        )
        self.assertEqual(checkpoint_global_step({"training": {"steps": 500}}), 500)
        self.assertEqual(checkpoint_global_step(None), 0)


if __name__ == "__main__":
    unittest.main()
