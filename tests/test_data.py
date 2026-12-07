import hashlib
import json
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import MagicMock, patch

from llm_experiment.data import WIKI_SOURCES, fetch_random_pages, write_dataset


class DatasetTests(unittest.TestCase):
    def test_dataset_manifest_tracks_disjoint_splits_and_checksums(self) -> None:
        pages = []
        for index in range(1, 6):
            source = WIKI_SOURCES[(index - 1) % len(WIKI_SOURCES)]
            pages.append(
                {
                    "pageid": index,
                    "revision_id": index * 10,
                    "title": "Sample article " + str(index),
                    "url": source["article_url_prefix"] + str(index),
                    "text": ("article body " + str(index) + " ") * 150,
                    "source_id": source["id"],
                    "source_name": source["name"],
                    "source_api": source["api_url"],
                    "source_license": source["license"],
                    "license_policy_url": source["license_policy_url"],
                }
            )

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
                (page["source_id"], page["pageid"])
                for page in manifest["pages"]
                if page["split"] == "train"
            }
            validation_ids = {
                (page["source_id"], page["pageid"])
                for page in manifest["pages"]
                if page["split"] == "validation"
            }
            self.assertFalse(training_ids & validation_ids)
            self.assertEqual(
                training_ids | validation_ids,
                {(page["source_id"], page["pageid"]) for page in pages},
            )
            self.assertEqual(
                {source["id"] for source in manifest["sources"]},
                {source["id"] for source in WIKI_SOURCES},
            )
            self.assertTrue(all(page["revision_id"] for page in manifest["pages"]))
            self.assertTrue(all(page["license_policy_url"] for page in manifest["pages"]))

    def test_fetch_rotates_across_configured_wikis(self) -> None:
        requested_hosts: list[str] = []

        def fake_urlopen(request, timeout=45):
            host = urllib.parse.urlparse(request.full_url).hostname
            requested_hosts.append(host)
            source = next(
                item
                for item in WIKI_SOURCES
                if urllib.parse.urlparse(item["api_url"]).hostname == host
            )
            page_id = len(requested_hosts)
            payload = {
                "query": {
                    "pages": [
                        {
                            "pageid": page_id,
                            "lastrevid": page_id * 100,
                            "title": "Collected page " + str(page_id),
                            "fullurl": source["article_url_prefix"] + str(page_id),
                            "extract": ("A sufficiently long source extract. " * 20),
                        }
                    ]
                }
            }
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = json.dumps(payload).encode("utf-8")
            return response

        with patch(
            "llm_experiment.data.urllib.request.urlopen", side_effect=fake_urlopen
        ), patch("llm_experiment.data.time.sleep"):
            pages = fetch_random_pages(target_pages=len(WIKI_SOURCES))

        self.assertEqual(
            {page["source_id"] for page in pages},
            {source["id"] for source in WIKI_SOURCES},
        )
        self.assertEqual(
            set(requested_hosts),
            {
                urllib.parse.urlparse(source["api_url"]).hostname
                for source in WIKI_SOURCES
            },
        )
        self.assertTrue(all(page["revision_id"] for page in pages))


if __name__ == "__main__":
    unittest.main()
