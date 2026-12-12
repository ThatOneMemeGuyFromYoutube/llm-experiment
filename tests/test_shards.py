import hashlib
import tempfile
import unittest
from pathlib import Path

from llm_experiment.shards import join_shards, split_checkpoint


class ShardTests(unittest.TestCase):
    def test_split_rejects_excessive_shard_count(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "checkpoint.pt"
            source.write_bytes(b"0123456789" * 10)
            with self.assertRaises(ValueError):
                split_checkpoint(source, root / "shards", max_shard_bytes=10, max_shards=5)

    def test_split_and_join_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / "model.pt"
            original.write_bytes(bytes(range(256)) * 300)
            shard_dir = root / "shards"
            manifest = split_checkpoint(original, shard_dir, max_shard_bytes=8192)
            self.assertGreater(len(manifest["shards"]), 1)
            for shard in manifest["shards"]:
                self.assertLessEqual(shard["size_bytes"], 8192)
            rebuilt = root / "rebuilt.pt"
            join_shards(shard_dir / "shard-manifest.json", rebuilt)
            self.assertEqual(
                hashlib.sha256(original.read_bytes()).hexdigest(),
                hashlib.sha256(rebuilt.read_bytes()).hexdigest(),
            )

    def test_rejects_corrupted_shard(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / "model.pt"
            original.write_bytes(b"test checkpoint data" * 100)
            shard_dir = root / "shards"
            split_checkpoint(original, shard_dir, max_shard_bytes=128)
            first = next(shard_dir.glob("model-00001-of-*.bin"))
            first.write_bytes(b"corrupted")
            output = root / "should-not-exist.pt"
            with self.assertRaises(ValueError):
                join_shards(shard_dir / "shard-manifest.json", output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
