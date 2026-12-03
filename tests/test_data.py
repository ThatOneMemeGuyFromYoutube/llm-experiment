import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_experiment.data import write_dataset


class DatasetTests(unittest.TestCase):
    def test_dataset_manifest_tracks_disjoint_splits_and_checksums(self) -> None:
        pages = [
            {
                "pageid": index,
                "title": "Sample article " + str(index),
                "url": "https://en.wikipedia.org/?curid=" + str(index),
                "text": ("article body " + str(index) + " ") * 150,
            }
            for index in range(1, 6)
        ]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with patch("llm_experiment.data.fetch_random_pages", return_value=pages):
                manifest = write_dataset(output, target_pages=5, seed=7)

            train = (output / "train.txt").read_bytes()
            validation = (output / "val.txt").read_bytes()
            split = manifest["split"]
            self.assertEqual(split["training_pages"], 4)
            self.assertEqual(split["validation_pages"], 1)
            self.assertEqual(split["training_bytes"], len(train))
            self.assertEqual(split["validation_bytes"], len(validation))
            self.assertEqual(
                split["training_sha256"], hashlib.sha256(train).hexdigest()
            )
            self.assertEqual(
                split["validation_sha256"], hashlib.sha256(validation).hexdigest()
            )
            training_ids = {
                page["pageid"] for page in manifest["pages"] if page["split"] == "train"
            }
            validation_ids = {
                page["pageid"]
                for page in manifest["pages"]
                if page["split"] == "validation"
            }
            self.assertFalse(training_ids & validation_ids)
            self.assertEqual(training_ids | validation_ids, {1, 2, 3, 4, 5})


if __name__ == "__main__":
    unittest.main()
