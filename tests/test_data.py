import gzip
import hashlib
import json
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import MagicMock, patch

from llm_experiment.data import (
    MEDIAWIKI_SOURCES,
    OPENASSISTANT_SOURCE,
    fetch_openassistant_pairs,
    fetch_random_pages,
    write_dataset,
)


def wiki_page(index: int, source: dict[str, str]) -> dict[str, object]:
    return {
        "document_id": source["id"] + ":" + str(index),
        "pageid": index,
        "revision_id": index * 10,
        "title": "Sample article " + str(index),
        "url": source["article_url_prefix"] + str(index),
        "text": ("article body " + str(index) + " ") * 150,
        "source_id": source["id"],
        "source_name": source["name"],
        "source_url": source["url"],
        "source_api": source["api_url"],
        "source_license": source["license"],
        "license_policy_url": source["license_policy_url"],
    }


class DatasetTests(unittest.TestCase):
    def test_dataset_manifest_tracks_disjoint_splits_and_checksums(self) -> None:
        pages = [
            wiki_page(index, MEDIAWIKI_SOURCES[(index - 1) % len(MEDIAWIKI_SOURCES)])
            for index in range(1, 6)
        ]
        source_ids = [source["id"] for source in MEDIAWIKI_SOURCES]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with patch("llm_experiment.data.fetch_random_pages", return_value=pages):
                manifest = write_dataset(
                    output, target_pages=5, seed=7, source_ids=source_ids
                )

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
                page["document_id"]
                for page in manifest["pages"]
                if page["split"] == "train"
            }
            validation_ids = {
                page["document_id"]
                for page in manifest["pages"]
                if page["split"] == "validation"
            }
            self.assertFalse(training_ids & validation_ids)
            self.assertEqual(
                training_ids | validation_ids,
                {page["document_id"] for page in pages},
            )
            self.assertEqual(
                {source["id"] for source in manifest["sources"]},
                set(source_ids),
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
                for item in MEDIAWIKI_SOURCES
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

        source_ids = [source["id"] for source in MEDIAWIKI_SOURCES]
        with patch(
            "llm_experiment.data.urllib.request.urlopen", side_effect=fake_urlopen
        ), patch("llm_experiment.data.time.sleep"):
            pages = fetch_random_pages(
                target_pages=len(MEDIAWIKI_SOURCES), source_ids=source_ids
            )

        self.assertEqual(
            {page["source_id"] for page in pages},
            set(source_ids),
        )
        self.assertEqual(
            set(requested_hosts),
            {
                urllib.parse.urlparse(source["api_url"]).hostname
                for source in MEDIAWIKI_SOURCES
            },
        )
        self.assertTrue(all(page["revision_id"] for page in pages))

    def test_openassistant_import_filters_and_records_source_hash(self) -> None:
        def message(
            message_id: str,
            role: str,
            text: str,
            parent_id: str | None = None,
            **extra: object,
        ) -> dict[str, object]:
            return {
                "message_id": message_id,
                "parent_id": parent_id,
                "role": role,
                "text": text,
                "lang": "en",
                "review_result": True,
                "review_count": 2,
                "deleted": False,
                "synthetic": False,
                "labels": {"spam": {"value": 0.0}, "pii": {"value": 0.0}},
                **extra,
            }

        records = [
            message("prompt-1", "prompter", "How does a hash table work?"),
            message(
                "answer-1",
                "assistant",
                "A hash table stores key-value pairs and uses a hash function to "
                "choose a bucket for fast lookup and insertion.",
                parent_id="prompt-1",
            ),
            message(
                "synthetic-answer",
                "assistant",
                "This synthetic response should never enter the training corpus.",
                parent_id="prompt-1",
                synthetic=True,
            ),
            message(
                "prompt-pii",
                "prompter",
                "This prompt is marked as containing private information.",
                labels={"pii": {"value": 1.0}},
            ),
            message(
                "answer-pii",
                "assistant",
                "This reply belongs to a prompt that should have been rejected.",
                parent_id="prompt-pii",
            ),
            message(
                "prompt-es",
                "prompter",
                "¿Cómo funciona una tabla hash?",
                lang="es",
            ),
            message(
                "answer-es",
                "assistant",
                "Una tabla hash guarda pares de clave y valor para búsquedas.",
                parent_id="prompt-es",
                lang="es",
            ),
        ]

        with tempfile.TemporaryDirectory() as temp:
            cache_file = Path(temp) / "oasst.jsonl.gz"
            with gzip.open(cache_file, "wt", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(record) + "\n")
            expected_digest = hashlib.sha256(cache_file.read_bytes()).hexdigest()
            with patch("llm_experiment.data._download_cached_file"):
                pairs, digest = fetch_openassistant_pairs(10, cache_file, seed=5)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["message_id"], "answer-1")
        self.assertEqual(pairs[0]["parent_message_id"], "prompt-1")
        self.assertEqual(digest, expected_digest)
        self.assertEqual(pairs[0]["source_dataset_revision"], OPENASSISTANT_SOURCE["dataset_revision"])
        self.assertNotIn("user_id", pairs[0])


if __name__ == "__main__":
    unittest.main()
