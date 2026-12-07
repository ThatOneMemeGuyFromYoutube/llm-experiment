"""Collect attributed text from English Wikimedia projects for model training."""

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


WIKI_SOURCES: tuple[dict[str, str], ...] = (
    {
        "id": "wikipedia",
        "name": "English Wikipedia",
        "api_url": "https://en.wikipedia.org/w/api.php",
        "article_url_prefix": "https://en.wikipedia.org/?curid=",
        "license": "CC BY-SA 4.0; page-specific exceptions or imported material may differ.",
        "license_policy_url": "https://en.wikipedia.org/wiki/Wikipedia:Copyrights",
    },
    {
        "id": "wikibooks",
        "name": "English Wikibooks",
        "api_url": "https://en.wikibooks.org/w/api.php",
        "article_url_prefix": "https://en.wikibooks.org/?curid=",
        "license": (
            "Generally dual-licensed under CC BY-SA 4.0 and GFDL; some pages "
            "or contributions may have different terms."
        ),
        "license_policy_url": "https://en.wikibooks.org/wiki/Wikibooks:Copyrights",
    },
    {
        "id": "wikivoyage",
        "name": "English Wikivoyage",
        "api_url": "https://en.wikivoyage.org/w/api.php",
        "article_url_prefix": "https://en.wikivoyage.org/?curid=",
        "license": (
            "Generally CC BY-SA 4.0 or a compatible license; page-specific "
            "exceptions or imported material may differ."
        ),
        "license_policy_url": "https://en.wikivoyage.org/wiki/Wikivoyage:Copyleft",
    },
)

USER_AGENT = (
    "LLMExperiment/0.1 "
    "(educational research; https://github.com/ThatOneMemeGuyFromYoutube/llm-experiment)"
)


def _select_sources(source_ids: list[str] | None = None) -> list[dict[str, str]]:
    available = {source["id"]: source for source in WIKI_SOURCES}
    requested = source_ids or [source["id"] for source in WIKI_SOURCES]
    if not requested:
        raise ValueError("At least one Wikimedia source must be selected.")

    selected: list[dict[str, str]] = []
    for source_id in dict.fromkeys(requested):
        if source_id not in available:
            choices = ", ".join(available)
            raise ValueError(f"Unknown source '{source_id}'. Choose from: {choices}.")
        selected.append(available[source_id])
    return selected


def fetch_random_pages(
    target_pages: int = 30, source_ids: list[str] | None = None
) -> list[dict[str, Any]]:
    """Fetch random main-namespace extracts, rotating across selected wikis."""
    pages: list[dict[str, Any]] = []
    known_page_ids: set[tuple[str, str]] = set()
    active_sources = _select_sources(source_ids)
    source_errors: dict[str, str] = {}
    attempts = 0
    source_cursor = 0
    # Random pages are filtered for length and disambiguation pages, so a
    # batch of ten often yields far fewer than ten training examples.
    max_attempts = max(120, target_pages * 8)

    while len(pages) < target_pages and attempts < max_attempts and active_sources:
        attempts += 1
        source = active_sources[source_cursor % len(active_sources)]
        source_cursor += 1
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
            source["api_url"] + "?" + urllib.parse.urlencode(query),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        last_error: Exception | None = None
        for retry in range(3):
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                page_items = payload.get("query", {}).get("pages", [])
                for page in page_items:
                    page_id = str(page.get("pageid", ""))
                    title = str(page.get("title", "")).strip()
                    extract = html.unescape(str(page.get("extract", "")))
                    extract = re.sub(r"\n{3,}", "\n\n", extract).strip()
                    identity = (source["id"], page_id)
                    if (
                        not page_id
                        or identity in known_page_ids
                        or not title
                        or len(extract) < 300
                        or "may refer to:" in extract[:500].lower()
                    ):
                        continue

                    extract = extract[:12000]
                    page_url = page.get("fullurl") or (
                        source["article_url_prefix"] + page_id
                    )
                    pages.append(
                        {
                            "pageid": int(page_id),
                            "revision_id": page.get("lastrevid"),
                            "title": title,
                            "url": page_url,
                            "text": extract,
                            "source_id": source["id"],
                            "source_name": source["name"],
                            "source_api": source["api_url"],
                            "source_license": source["license"],
                            "license_policy_url": source["license_policy_url"],
                        }
                    )
                    known_page_ids.add(identity)
                    if len(pages) >= target_pages:
                        break
                last_error = None
                source_errors.pop(source["id"], None)
                break
            except Exception as exc:
                last_error = exc
                if retry < 2:
                    time.sleep(2**retry)

        if last_error is not None:
            source_errors[source["id"]] = str(last_error)
            # A temporarily unavailable project should not block collection
            # from the remaining Wikimedia sources.
            active_sources = [
                item for item in active_sources if item["id"] != source["id"]
            ]
            source_cursor = 0
            continue

        if len(pages) < target_pages:
            time.sleep(0.5)

    if len(pages) < 4:
        unavailable = (
            " Source errors: "
            + "; ".join(f"{source}: {error}" for source, error in source_errors.items())
            if source_errors
            else ""
        )
        raise RuntimeError(
            f"The Wikimedia APIs returned only {len(pages)} usable pages after "
            f"{attempts} batches; need at least 4. Try again later or reduce --pages."
            f"{unavailable}"
        )
    return pages


def article_document(page: dict[str, Any]) -> str:
    source_name = page.get("source_name", "Wikimedia")
    return (
        "Source: "
        + source_name
        + "\nArticle: "
        + page["title"]
        + "\n\n"
        + page["text"]
        + "\n"
    )


def write_dataset(
    output_dir: Path,
    target_pages: int = 30,
    seed: int = 1337,
    source_ids: list[str] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_sources = _select_sources(source_ids)
    pages = fetch_random_pages(target_pages=target_pages, source_ids=source_ids)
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
    validation_ids = {
        (page.get("source_id"), page["pageid"]) for page in validation_pages
    }
    source_page_counts = {
        source["id"]: sum(1 for page in pages if page.get("source_id") == source["id"])
        for source in selected_sources
    }
    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "English Wikipedia, Wikibooks, and Wikivoyage via the MediaWiki Action API",
        "source_api": "Multiple MediaWiki Action API endpoints; see sources below.",
        "source_license": (
            "Project-level default license notices are listed per source. Individual "
            "pages may include exceptions, imported text, or other material with "
            "different terms; review each page and its history before redistribution."
        ),
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "sources": [
            {
                **source,
                "pages_collected": source_page_counts[source["id"]],
            }
            for source in selected_sources
        ],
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
                "revision_id": page.get("revision_id"),
                "title": page["title"],
                "url": page["url"],
                "source_id": page.get("source_id"),
                "source_name": page.get("source_name"),
                "source_api": page.get("source_api"),
                "source_license": page.get("source_license"),
                "license_policy_url": page.get("license_policy_url"),
                "split": (
                    "validation"
                    if (page.get("source_id"), page["pageid"]) in validation_ids
                    else "train"
                ),
            }
            for page in pages
        ],
        "attribution_note": (
            "The manifest records each page's project, title, canonical URL, page ID, "
            "latest revision ID, API endpoint, and project license-policy URL. These "
            "references help locate contributor history and applicable terms; they "
            "do not replace page-level license review or required attribution."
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
    parser.add_argument(
        "--sources",
        default=",".join(source["id"] for source in WIKI_SOURCES),
        help="Comma-separated source IDs (default: all configured English Wikimedia wikis).",
    )
    args = parser.parse_args()
    if args.pages < 4 or args.pages > 50:
        parser.error("--pages must be between 4 and 50.")
    source_ids = [source_id.strip() for source_id in args.sources.split(",") if source_id.strip()]
    try:
        manifest = write_dataset(args.output_dir, args.pages, args.seed, source_ids)
    except ValueError as exc:
        parser.error(str(exc))
    source_summary = ", ".join(
        f"{source['id']}={source['pages_collected']}"
        for source in manifest["sources"]
    )
    print(
        "Fetched {0} pages ({1} train / {2} validation) from {3}.".format(
            len(manifest["pages"]),
            manifest["split"]["training_pages"],
            manifest["split"]["validation_pages"],
            source_summary,
        )
    )


if __name__ == "__main__":
    main()
