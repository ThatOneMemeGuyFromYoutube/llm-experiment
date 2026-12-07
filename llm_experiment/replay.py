"""Verify and append the previous release's fresh training corpus."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replay_previous_corpus(
    data_dir: Path,
    previous_corpus: Path,
    previous_manifest_path: Path,
    previous_release: str,
) -> dict[str, Any]:
    current_train_path = data_dir / "train.txt"
    current_manifest_path = data_dir / "data-manifest.json"
    current_train = current_train_path.read_bytes()
    current_manifest = json.loads(current_manifest_path.read_text(encoding="utf-8"))
    prior_train = previous_corpus.read_bytes()
    prior_manifest_bytes = previous_manifest_path.read_bytes()
    prior_manifest = json.loads(prior_manifest_bytes.decode("utf-8"))

    prior_split = prior_manifest.get("split", {})
    expected_prior_digest = (
        prior_manifest.get("fresh_training_sha256")
        or prior_split.get("fresh_training_sha256")
        or prior_split.get("training_sha256")
    )
    actual_prior_digest = sha256_bytes(prior_train)
    if not expected_prior_digest:
        raise ValueError("Previous data manifest has no training-corpus SHA-256.")
    if actual_prior_digest != expected_prior_digest:
        raise ValueError(
            "Previous training-corpus checksum does not match its data manifest."
        )

    current_split = current_manifest.setdefault("split", {})
    fresh_training_pages = int(current_split.get("training_pages", 0))
    fresh_training_digest = sha256_bytes(current_train)
    fresh_training_bytes = len(current_train)
    prior_pages = [
        page
        for page in prior_manifest.get("pages", [])
        if isinstance(page, dict) and page.get("split") == "train"
    ]
    prior_training_pages = int(
        prior_split.get(
            "fresh_training_pages",
            prior_split.get("training_pages", len(prior_pages)),
        )
    )

    separator = b"\n\n" if prior_train and current_train else b""
    combined_train = prior_train + separator + current_train
    combined_digest = sha256_bytes(combined_train)
    replay_manifest_digest = sha256_bytes(prior_manifest_bytes)

    current_split.update(
        {
            "fresh_training_pages": fresh_training_pages,
            "fresh_training_bytes": fresh_training_bytes,
            "fresh_training_sha256": fresh_training_digest,
            "replay_training_pages": prior_training_pages,
            "replay_training_bytes": len(prior_train),
            "replay_training_sha256": actual_prior_digest,
            "training_pages": fresh_training_pages + prior_training_pages,
            "training_bytes": len(combined_train),
            "training_sha256": combined_digest,
        }
    )
    replayed_page_records = []
    for page in prior_pages:
        replayed = dict(page)
        replayed["split"] = "replay_train"
        replayed["replayed_from_release"] = previous_release
        replayed_page_records.append(replayed)
    current_manifest.setdefault("pages", []).extend(replayed_page_records)
    replay_record = {
        "strategy": "one-release rolling corpus replay plus persistent model weights",
        "previous_release": previous_release,
        "previous_training_corpus_sha256": actual_prior_digest,
        "previous_training_corpus_bytes": len(prior_train),
        "previous_manifest_sha256": replay_manifest_digest,
        "previous_training_pages_replayed": prior_training_pages,
        "previous_page_records_replayed": len(replayed_page_records),
        "fresh_corpus_sha256": fresh_training_digest,
        "combined_training_corpus_sha256": combined_digest,
    }
    current_manifest["replay"] = replay_record

    current_train_path.write_bytes(combined_train)
    current_manifest_path.write_text(
        json.dumps(current_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return replay_record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--previous-corpus", type=Path, required=True)
    parser.add_argument("--previous-manifest", type=Path, required=True)
    parser.add_argument("--previous-release", required=True)
    args = parser.parse_args()
    result = replay_previous_corpus(
        args.data_dir,
        args.previous_corpus,
        args.previous_manifest,
        args.previous_release,
    )
    print(
        "Replayed {0} prior training documents ({1} bytes) from {2}.".format(
            result["previous_training_pages_replayed"],
            result["previous_training_corpus_bytes"],
            result["previous_release"],
        )
    )


if __name__ == "__main__":
    main()
