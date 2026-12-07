import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from llm_experiment.replay import replay_previous_corpus


class ReplayTests(unittest.TestCase):
    def test_replay_verifies_checksum_and_records_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = root / "data"
            prior_dir = root / "prior"
            data_dir.mkdir()
            prior_dir.mkdir()

            fresh = b"fresh corpus bytes " * 100
            previous = b"previous corpus bytes " * 100
            (data_dir / "train.txt").write_bytes(fresh)
            previous_corpus = prior_dir / "training-corpus.txt"
            previous_corpus.write_bytes(previous)

            current_manifest = {
                "split": {
                    "training_pages": 3,
                    "training_bytes": len(fresh),
                    "training_sha256": hashlib.sha256(fresh).hexdigest(),
                },
                "pages": [
                    {"document_id": "current-1", "split": "train", "source_id": "nixos"}
                ],
            }
            (data_dir / "data-manifest.json").write_text(json.dumps(current_manifest))

            previous_manifest = {
                "split": {
                    "training_pages": 2,
                    "training_bytes": len(previous),
                    "training_sha256": hashlib.sha256(previous).hexdigest(),
                },
                "pages": [
                    {"document_id": "old-1", "split": "train", "source_id": "gentoo"},
                    {"document_id": "old-2", "split": "train", "source_id": "openassistant"},
                    {"document_id": "old-val", "split": "validation", "source_id": "nixos"},
                ],
            }
            previous_manifest_path = prior_dir / "data-manifest.json"
            previous_manifest_path.write_text(json.dumps(previous_manifest))

            result = replay_previous_corpus(
                data_dir,
                previous_corpus,
                previous_manifest_path,
                "daily-previous",
            )

            combined = previous + b"\n\n" + fresh
            actual = (data_dir / "train.txt").read_bytes()
            manifest = json.loads((data_dir / "data-manifest.json").read_text())
            self.assertEqual(actual, combined)
            self.assertEqual(
                manifest["split"]["training_sha256"],
                hashlib.sha256(combined).hexdigest(),
            )
            self.assertEqual(manifest["split"]["fresh_training_sha256"], hashlib.sha256(fresh).hexdigest())
            self.assertEqual(manifest["split"]["training_pages"], 5)
            self.assertEqual(manifest["split"]["replay_training_pages"], 2)
            self.assertEqual(result["previous_training_pages_replayed"], 2)
            replayed = [
                page for page in manifest["pages"] if page["split"] == "replay_train"
            ]
            self.assertEqual(len(replayed), 2)
            self.assertTrue(all(page["replayed_from_release"] == "daily-previous" for page in replayed))

    def test_replay_rejects_bad_previous_corpus_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = root / "data"
            prior_dir = root / "prior"
            data_dir.mkdir()
            prior_dir.mkdir()
            (data_dir / "train.txt").write_bytes(b"new" * 100)
            (data_dir / "data-manifest.json").write_text(
                json.dumps({"split": {"training_pages": 1}})
            )
            previous_corpus = prior_dir / "training-corpus.txt"
            previous_corpus.write_bytes(b"unverified old data")
            previous_manifest = prior_dir / "data-manifest.json"
            previous_manifest.write_text(
                json.dumps({"split": {"training_sha256": "not-the-real-checksum"}})
            )
            with self.assertRaises(ValueError):
                replay_previous_corpus(
                    data_dir, previous_corpus, previous_manifest, "old-release"
                )


if __name__ == "__main__":
    unittest.main()
