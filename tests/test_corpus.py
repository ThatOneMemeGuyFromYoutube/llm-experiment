import hashlib
import tempfile
import unittest
from pathlib import Path

from llm_experiment.corpus import join_corpus, split_corpus


class CorpusShardingTests(unittest.TestCase):
    def test_split_and_join_preserves_bytes_and_checksums(self) -> None:
        payload = (b"large-ish training corpus " * 70000) + b"tail"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "training-corpus.txt"
            output_dir = root / "assets"
            joined = root / "joined.txt"
            source.write_bytes(payload)

            manifest = split_corpus(source, output_dir, max_shard_bytes=256 * 1024)
            self.assertGreater(len(manifest["shards"]), 1)
            self.assertEqual(manifest["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertTrue(all(item["size_bytes"] <= 256 * 1024 for item in manifest["shards"]))

            join_corpus(output_dir / "training-corpus-manifest.json", joined)
            self.assertEqual(joined.read_bytes(), payload)

    def test_join_rejects_corrupted_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "training-corpus.txt"
            output_dir = root / "assets"
            source.write_bytes(b"real training data " * 50000)
            split_corpus(source, output_dir, max_shard_bytes=64 * 1024)
            first_chunk = next(output_dir.glob("training-corpus-*-of-*.txt"))
            first_chunk.write_bytes(first_chunk.read_bytes() + b"corruption")
            joined = root / "joined.txt"
            with self.assertRaises(ValueError):
                join_corpus(output_dir / "training-corpus-manifest.json", joined)
            self.assertFalse(joined.exists())

    def test_split_enforces_chunk_count_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "training-corpus.txt"
            source.write_bytes(b"x" * 100)
            with self.assertRaises(ValueError):
                split_corpus(source, root / "assets", max_shard_bytes=10, max_shards=5)


if __name__ == "__main__":
    unittest.main()
