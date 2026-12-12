"""Collect attributed technical wiki and open conversation text for training."""

import argparse
import gzip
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


MEDIAWIKI_SOURCES: tuple[dict[str, str], ...] = (
    {
        "id": "wikipedia",
        "name": "English Wikipedia",
        "api_url": "https://en.wikipedia.org/w/api.php",
        "article_url_prefix": "https://en.wikipedia.org/?curid=",
        "url": "https://en.wikipedia.org/",
        "license": "CC BY-SA 4.0; page-specific exceptions or imported material may differ.",
        "license_policy_url": "https://en.wikipedia.org/wiki/Wikipedia:Copyrights",
    },
    {
        "id": "wikibooks",
        "name": "English Wikibooks",
        "api_url": "https://en.wikibooks.org/w/api.php",
        "article_url_prefix": "https://en.wikibooks.org/?curid=",
        "url": "https://en.wikibooks.org/",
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
        "url": "https://en.wikivoyage.org/",
        "license": (
            "Generally CC BY-SA 4.0 or a compatible license; page-specific "
            "exceptions or imported material may differ."
        ),
        "license_policy_url": "https://en.wikivoyage.org/wiki/Wikivoyage:Copyleft",
    },
    {
        "id": "gentoo",
        "name": "Gentoo Wiki",
        "api_url": "https://wiki.gentoo.org/api.php",
        "article_url_prefix": "https://wiki.gentoo.org/wiki/Special:Redirect/page/",
        "url": "https://wiki.gentoo.org/",
        "license": "CC BY-SA 4.0 unless a page states otherwise.",
        "license_policy_url": "https://wiki.gentoo.org/wiki/Gentoo_Wiki:About",
    },
    {
        "id": "nixos",
        "name": "Official NixOS Wiki",
        "api_url": "https://wiki.nixos.org/w/api.php",
        "article_url_prefix": "https://wiki.nixos.org/wiki/Special:Redirect/page/",
        "url": "https://wiki.nixos.org/",
        "license": "MIT License; check page-level notices and linked third-party content.",
        "license_policy_url": "https://wiki.nixos.org/wiki/Official_NixOS_Wiki:About",
    },
)

# Backwards-compatible name used by existing tests and downstream callers.
WIKI_SOURCES = MEDIAWIKI_SOURCES

OPENASSISTANT_SOURCE: dict[str, str] = {
    "id": "openassistant",
    "name": "OpenAssistant Conversations (OASST1)",
    "type": "dataset",
    "url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
    "dataset_revision": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
    "file_name": "2023-04-12_oasst_ready.messages.jsonl.gz",
    "file_url": (
        "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/"
        "fdf72ae0827c1cda404aff25b6603abec9e3399b/"
        "2023-04-12_oasst_ready.messages.jsonl.gz"
    ),
    "license": "Apache-2.0 as declared by the dataset repository.",
    "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
    "license_policy_url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
}

ALL_SOURCES: tuple[dict[str, str], ...] = (
    *MEDIAWIKI_SOURCES,
    OPENASSISTANT_SOURCE,
)

USER_AGENT = (
    "LLMExperiment/0.1 "
    "(educational research; https://github.com/ThatOneMemeGuyFromYoutube/llm-experiment)"
)


def _select_sources(source_ids: list[str] | None = None) -> list[dict[str, str]]:
    available = {source["id"]: source for source in ALL_SOURCES}
    requested = (
        list(available)
        if source_ids is None
        else list(dict.fromkeys(source_ids))
    )
    if not requested:
        raise ValueError("At least one training-data source must be selected.")

    selected: list[dict[str, str]] = []
    for source_id in requested:
        if source_id not in available:
            choices = ", ".join(available)
            raise ValueError(f"Unknown source '{source_id}'. Choose from: {choices}.")
        selected.append(available[source_id])
    return selected


def _download_cached_file(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/octet-stream"},
    )
    last_error: Exception | None = None
    for retry in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                with temporary.open("wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
            if temporary.stat().st_size == 0:
                raise IOError("Downloaded dataset file was empty.")
            temporary.replace(destination)
            return
        except Exception as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            if retry < 2:
                time.sleep(2**retry)
    raise RuntimeError("Unable to download the pinned OpenAssistant dataset.") from last_error


def _message_is_usable(message: dict[str, Any]) -> bool:
    if (
        message.get("lang") != "en"
        or message.get("deleted", False)
        or message.get("synthetic", False)
        or message.get("review_result") is False
    ):
        return False

    labels = message.get("labels") or {}
    if isinstance(labels, dict):
        for label_name in ("spam", "pii", "not_appropriate", "hate_speech", "sexual_content"):
            label = labels.get(label_name, {})
            value = label.get("value", 0.0) if isinstance(label, dict) else label
            try:
                if float(value or 0.0) > 0.0:
                    return False
            except (TypeError, ValueError):
                continue

    detoxify = message.get("detoxify") or {}
    if isinstance(detoxify, dict):
        for label_name, threshold in (
            ("severe_toxicity", 0.2),
            ("sexual_explicit", 0.2),
            ("threat", 0.5),
            ("identity_attack", 0.5),
        ):
            try:
                if float(detoxify.get(label_name, 0.0) or 0.0) >= threshold:
                    return False
            except (TypeError, ValueError):
                continue

    return True


def fetch_openassistant_pairs(
    target_pairs: int,
    cache_path: Path,
    seed: int = 1337,
) -> tuple[list[dict[str, Any]], str]:
    """Reservoir-sample reviewed English prompt/answer pairs from pinned OASST1."""
    if target_pairs < 1:
        return [], ""
    _download_cached_file(OPENASSISTANT_SOURCE["file_url"], cache_path)
    digest = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    rng = random.Random(seed)
    prompts: dict[str, dict[str, Any]] = {}
    selected: list[dict[str, Any]] = []
    seen = 0

    with gzip.open(cache_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict) or not _message_is_usable(message):
                continue

            role = message.get("role")
            message_text = str(message.get("text", "")).strip()
            message_id = str(message.get("message_id", ""))
            if not message_id or not message_text:
                continue

            if role == "prompter":
                if len(message_text) >= 20:
                    prompts[message_id] = message
                continue

            if role != "assistant" or len(message_text) < 40:
                continue
            parent_id = str(message.get("parent_id", ""))
            prompt = prompts.get(parent_id)
            if prompt is None:
                continue

            prompt_text = str(prompt.get("text", "")).strip()
            if not _message_is_usable(prompt) or len(prompt_text) < 20:
                continue

            pair = {
                "document_id": "openassistant:" + message_id,
                "message_id": message_id,
                "parent_message_id": parent_id,
                "created_date": message.get("created_date"),
                "title": "OpenAssistant conversation",
                "url": OPENASSISTANT_SOURCE["url"],
                "text": message_text,
                "prompt_text": prompt_text,
                "source_id": OPENASSISTANT_SOURCE["id"],
                "source_name": OPENASSISTANT_SOURCE["name"],
                "source_url": OPENASSISTANT_SOURCE["url"],
                "source_license": OPENASSISTANT_SOURCE["license"],
                "license_policy_url": OPENASSISTANT_SOURCE["license_policy_url"],
                "source_file_url": OPENASSISTANT_SOURCE["file_url"],
                "source_dataset_revision": OPENASSISTANT_SOURCE["dataset_revision"],
                "source_file_sha256": digest,
            }
            seen += 1
            if len(selected) < target_pairs:
                selected.append(pair)
            else:
                replacement = rng.randrange(seen)
                if replacement < target_pairs:
                    selected[replacement] = pair

    rng.shuffle(selected)
    return selected, digest


def fetch_random_pages(
    target_pages: int = 30,
    source_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch random main-namespace extracts, rotating across selected MediaWiki sites."""
    source_map = {source["id"]: source for source in MEDIAWIKI_SOURCES}
    selected_ids = (
        list(source_map)
        if source_ids is None
        else [source_id for source_id in dict.fromkeys(source_ids) if source_id in source_map]
    )
    active_sources = [source_map[source_id] for source_id in selected_ids]
    if target_pages <= 0 or not active_sources:
        return []

    pages: list[dict[str, Any]] = []
    known_page_ids: set[tuple[str, str]] = set()
    source_errors: dict[str, str] = {}
    attempts = 0
    source_cursor = 0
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
                            "document_id": source["id"] + ":" + page_id,
                            "pageid": int(page_id),
                            "revision_id": page.get("lastrevid"),
                            "title": title,
                            "url": page_url,
                            "text": extract,
                            "source_id": source["id"],
                            "source_name": source["name"],
                            "source_url": source["url"],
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
            active_sources = [
                item for item in active_sources if item["id"] != source["id"]
            ]
            source_cursor = 0
            continue

        if len(pages) < target_pages:
            time.sleep(0.5)

    if len(pages) < target_pages and not pages:
        errors = "; ".join(
            f"{source}: {error}" for source, error in source_errors.items()
        )
        raise RuntimeError(
            f"MediaWiki sources returned no usable pages after {attempts} batches."
            + (f" Errors: {errors}" if errors else "")
        )
    return pages


def article_document(page: dict[str, Any]) -> str:
    if page.get("source_id") == "openassistant":
        return (
            "Source: OpenAssistant Conversations (OASST1)\n"
            "Question: "
            + page["prompt_text"]
            + "\nAnswer: "
            + page["text"]
            + "\n"
        )
    return (
        "Source: "
        + page.get("source_name", "Wikimedia")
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
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cache_dir or (output_dir.parent / "data-cache")
    selected_sources = _select_sources(source_ids)
    selected_ids = [source["id"] for source in selected_sources]
    wiki_ids = [source_id for source_id in selected_ids if source_id != "openassistant"]
    use_openassistant = "openassistant" in selected_ids
    if use_openassistant and wiki_ids:
        openassistant_target = max(1, round(target_pages / 3))
        wiki_target = target_pages - openassistant_target
    elif use_openassistant:
        openassistant_target = target_pages
        wiki_target = 0
    else:
        openassistant_target = 0
        wiki_target = target_pages

    pages: list[dict[str, Any]] = []
    source_errors: dict[str, str] = {}
    if wiki_target:
        try:
            pages.extend(
                fetch_random_pages(target_pages=wiki_target, source_ids=wiki_ids)
            )
        except Exception as exc:
            source_errors["mediawiki"] = str(exc)

    openassistant_sha256 = None
    if openassistant_target:
        try:
            openassistant_pages, openassistant_sha256 = fetch_openassistant_pairs(
                openassistant_target,
                cache_dir / OPENASSISTANT_SOURCE["file_name"],
                seed=seed,
            )
            pages.extend(openassistant_pages)
        except Exception as exc:
            source_errors["openassistant"] = str(exc)

    if len(pages) < 4:
        errors = "; ".join(f"{name}: {error}" for name, error in source_errors.items())
        raise RuntimeError(
            f"Only {len(pages)} usable training documents were collected; need at least 4."
            + (f" Source errors: {errors}" if errors else "")
        )

    ordered = list(pages)
    random.Random(seed).shuffle(ordered)
    validation_count = max(1, len(ordered) // 10)
    validation_documents = ordered[:validation_count]
    training_documents = ordered[validation_count:]
    train_text = "\n\n".join(article_document(document) for document in training_documents)
    val_text = "\n\n".join(article_document(document) for document in validation_documents)

    train_bytes = train_text.encode("utf-8")
    val_bytes = val_text.encode("utf-8")
    if min(len(train_bytes), len(val_bytes)) < 1024:
        raise RuntimeError("Fetched text is too small for a meaningful train/validation split.")

    (output_dir / "train.txt").write_bytes(train_bytes)
    (output_dir / "val.txt").write_bytes(val_bytes)
    validation_ids = {
        document.get("document_id")
        or (document.get("source_id"), document.get("pageid"))
        for document in validation_documents
    }
    source_summaries = []
    for source in selected_sources:
        source_id = source["id"]
        collected = sum(1 for document in pages if document.get("source_id") == source_id)
        summary = {**source, "documents_collected": collected}
        if source_id == "openassistant":
            summary["source_file_sha256"] = openassistant_sha256
        source_summaries.append(summary)

    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "English Wikimedia technical wikis and the pinned OpenAssistant OASST1 dataset",
        "source_license": (
            "Each source has its own license and policy recorded below. Individual "
            "pages or messages may carry additional terms or exceptions; review source "
            "records before redistribution."
        ),
        "sources": source_summaries,
        "source_errors": source_errors,
        "split": {
            "training_pages": len(training_documents),
            "validation_pages": len(validation_documents),
            "training_bytes": len(train_bytes),
            "validation_bytes": len(val_bytes),
            "training_sha256": hashlib.sha256(train_bytes).hexdigest(),
            "validation_sha256": hashlib.sha256(val_bytes).hexdigest(),
        },
        "pages": [
            {
                "document_id": document.get("document_id"),
                "pageid": document.get("pageid"),
                "revision_id": document.get("revision_id"),
                "message_id": document.get("message_id"),
                "parent_message_id": document.get("parent_message_id"),
                "created_date": document.get("created_date"),
                "title": document.get("title"),
                "url": document.get("url"),
                "source_id": document.get("source_id"),
                "source_name": document.get("source_name"),
                "source_url": document.get("source_url"),
                "source_api": document.get("source_api"),
                "source_license": document.get("source_license"),
                "license_policy_url": document.get("license_policy_url"),
                "source_file_url": document.get("source_file_url"),
                "source_dataset_revision": document.get("source_dataset_revision"),
                "source_file_sha256": document.get("source_file_sha256"),
                "split": (
                    "validation"
                    if (
                        document.get("document_id")
                        or (document.get("source_id"), document.get("pageid"))
                    )
                    in validation_ids
                    else "train"
                ),
            }
            for document in pages
        ],
        "attribution_note": (
            "For wiki content, the manifest records the project, page title, canonical "
            "URL, page ID, last revision ID, API endpoint, and project license-policy URL. "
            "For OpenAssistant it records each answer and parent-prompt message ID, the "
            "pinned dataset revision, source file URL, and source-file SHA-256. User IDs "
            "are not copied into the manifest. These records help locate source material "
            "and contributor history but do not replace source-specific license review."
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
    parser.add_argument("--cache-dir", type=Path, default=Path("data-cache"))
    parser.add_argument("--pages", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--sources",
        default=",".join(source["id"] for source in ALL_SOURCES),
        help="Comma-separated source IDs; defaults to all configured sources.",
    )
    args = parser.parse_args()
    if args.pages < 4 or args.pages > 10000:
        parser.error("--pages must be between 4 and 10000.")
    source_ids = [
        source_id.strip()
        for source_id in args.sources.split(",")
        if source_id.strip()
    ]
    try:
        manifest = write_dataset(
            args.output_dir,
            args.pages,
            args.seed,
            source_ids,
            args.cache_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))
    source_summary = ", ".join(
        f"{source['id']}={source['documents_collected']}"
        for source in manifest["sources"]
    )
    print(
        "Fetched {0} documents ({1} train / {2} validation) from {3}.".format(
            len(manifest["pages"]),
            manifest["split"]["training_pages"],
            manifest["split"]["validation_pages"],
            source_summary,
        )
    )


if __name__ == "__main__":
    main()
