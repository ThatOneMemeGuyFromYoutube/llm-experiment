import unittest

from llm_experiment.upgrade import make_next_config


class ArchitectureProgressionTests(unittest.TestCase):
    def test_adds_layers_until_depth_ceiling_then_grows_width(self) -> None:
        config = {
            "vocab_size": 256,
            "block_size": 128,
            "n_layer": 15,
            "n_head": 4,
            "n_embd": 256,
        }
        deeper = make_next_config(config)
        self.assertEqual(deeper["n_layer"], 16)
        self.assertEqual(deeper["n_embd"], 256)
        wider = make_next_config(deeper)
        self.assertEqual(wider["n_layer"], 16)
        self.assertEqual(wider["n_embd"], 288)

    def test_holds_at_expanded_capacity_ceiling(self) -> None:
        config = {
            "vocab_size": 256,
            "block_size": 128,
            "n_layer": 16,
            "n_head": 4,
            "n_embd": 384,
        }
        next_config = make_next_config(config)
        self.assertEqual(next_config["n_layer"], 16)
        self.assertEqual(next_config["n_embd"], 384)
        self.assertIn("capacity ceiling", next_config["architecture_notes"])


if __name__ == "__main__":
    unittest.main()
