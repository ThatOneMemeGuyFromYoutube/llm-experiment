"""Fetch a fresh, attributed sample of Wikipedia article text."""

import argparse
import hashlib
import html
import json
import random
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "LLMExperiment/0.1 "
    "(educational research; https://github.com/ThatOneMemeGuyFromYoutube/llm-experiment)"
)


def fetch_random_pages(target_pages: int = 30) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    attempts = 0
    # Random pages are filtered for length and disambiguation pages, so a
    # batch of ten often yields far fewer than ten training examples.
    max_attempts = max(120, target_pages * 8)
    while len(pages) < target_pages and attempts < max_attempts:
        attempts += 1
        query = {
            "action": "query",
            "generator": "random",
            "grnnamespace": "0",
            "grnlimit": "10",
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": "1",
            "exsectionformat": "plain",
            "format": "json",
            "formatversion": "2",
        }
        request = urllib.request.Request(
            API_URL + "?" + urllib.parse.urlencode(query),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        last_error: Exception | None = None
        for retry in range(3):
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                page_items = payload.get("query", {}).get("pages", [])
                known_ids = {str(item.get("pageid")) for item in pages}
                for page in page_items:
                    page_id = str(page.get("pageid", ""))
                    title = str(page.get("title", "")).strip()
                    extract = html.unescape(str(page.get("extract", "")))
                    extract = re.sub(r"\n{3,}", "\n\n", extract).strip()
                    if (
                        not page_id
                        or page_id in known_ids
                        or not title
                        or len(extract) < 300
                        or "may refer to:" in extract[:500].lower()
                    ):
                        continue
                    extract = extract[:12000]
                    page_url = page.get("fullurl") or (
                        "https://en.wikipedia.org/?curid=" + page_id
                    )
                    pages.append(
                        {
                            "pageid": int(page_id),
                            "title": title,
                            "url": page_url,
                            "text": extract,
                        }
                    )
                    known_ids.add(page_id)
                    if len(pages) >= target_pages:
                        break
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                time.sleep(2 ** retry)
        if last_error is not None:
            raise RuntimeError("Unable to fetch Wikipedia pages after retries.") from last_error
        if len(pages) < target_pages:
            time.sleep(0.5)

    if len(pages) < 4:
        raise RuntimeError(
            f"The Wikimedia API returned only {len(pages)} usable pages after "
            f"{attempts} batches; need at least 4. Try again later or reduce --pages."
        )
    return pages


def article_document(page: dict[str, Any]) -> str:
    return "Article: " + page["title"] + "\n\n" + page["text"] + "\n"


def write_dataset(output_dir: Path, target_pages: int = 30, seed: int = 1337) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pages = fetch_random_pages(target_pages=target_pages)
    ordered = list(pages)
    random.Random(seed).shuffle(ordered)
    validation_count = max(1, len(ordered) // 10)
    validation_pages = ordered[:validation_count]
    training_pages = ordered[validation_count:]
    train_text = "\n\n".join(article_document(page) for page in training_pages)
    val_text = "\n\n".join(article_document(page) for page in validation_pages)

    train_bytes = train_text.encode("utf-8")
    val_bytes = val_text.encode("utf-8")
    if min(len(train_bytes), len(val_bytes)) < 1024:
        raise RuntimeError("Fetched text is too small for a meaningful train/validation split.")

    (output_dir / "train.txt").write_bytes(train_bytes)
    (output_dir / "val.txt").write_bytes(val_bytes)
    validation_ids = {page["pageid"] for page in validation_pages}
    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "English Wikipedia via the Wikimedia MediaWiki API",
        "source_api": API_URL,
        "source_license": (
            "Wikipedia text is generally distributed under Creative Commons "
            "Attribution-ShareAlike 4.0 International (CC BY-SA 4.0); verify "
            "each page's attribution and licensing details before redistribution."
        ),
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "split": {
            "training_pages": len(training_pages),
            "validation_pages": len(validation_pages),
            "training_bytes": len(train_bytes),
            "validation_bytes": len(val_bytes),
            "training_sha256": hashlib.sha256(train_bytes).hexdigest(),
            "validation_sha256": hashlib.sha256(val_bytes).hexdigest(),
        },
        "pages": [
            {
                "pageid": page["pageid"],
                "title": page["title"],
                "url": page["url"],
                "split": "validation" if page["pageid"] in validation_ids else "train",
            }
            for page in pages
        ],
        "attribution_note": (
            "Article titles and source URLs are included so downstream users can "
            "locate and attribute source material. This manifest is not a substitute "
            "for reviewing applicable license obligations."
        ),
    }
    (output_dir / "data-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--pages", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.pages < 4 or args.pages > 50:
        parser.error("--pages must be between 4 and 50.")
    manifest = write_dataset(args.output_dir, args.pages, args.seed)
    print(
        "Fetched {0} pages ({1} train / {2} validation).".format(
            len(manifest["pages"]),
            manifest["split"]["training_pages"],
            manifest["split"]["validation_pages"],
        )
    )


if __name__ == "__main__":
    main()
