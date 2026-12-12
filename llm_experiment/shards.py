"""Split and reassemble checkpoint files with size and SHA-256 verification."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


MIB = 1024 * 1024
COPY_BUFFER = 1024 * 1024


def split_checkpoint(
    source: Path,
    output_dir: Path,
    max_shard_bytes: int = 8 * MIB,
    max_shards: int = 990,
) -> dict[str, Any]:
    if max_shard_bytes < 1:
        raise ValueError("max_shard_bytes must be positive.")
    source_size = source.stat().st_size
    if source_size < 1:
        raise ValueError("Cannot shard an empty checkpoint.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_file in output_dir.glob("model-*-of-*.bin"):
        stale_file.unlink()

    if max_shards < 1:
        raise ValueError("max_shards must be positive.")
    part_count = math.ceil(source_size / max_shard_bytes)
    if part_count > max_shards:
        raise ValueError(
            f"Checkpoint needs {part_count} shards, exceeding the {max_shards}-shard limit."
        )
    shards = []
    full_digest = hashlib.sha256()
    with source.open("rb") as input_handle:
        for index in range(1, part_count + 1):
            filename = "model-{0:05d}-of-{1:05d}.bin".format(index, part_count)
            destination = output_dir / filename
            remaining = min(max_shard_bytes, source_size - (index - 1) * max_shard_bytes)
            shard_digest = hashlib.sha256()
            written = 0
            with destination.open("wb") as output_handle:
                while remaining:
                    chunk = input_handle.read(min(COPY_BUFFER, remaining))
                    if not chunk:
                        raise IOError("Unexpected end of checkpoint while sharding.")
                    output_handle.write(chunk)
                    shard_digest.update(chunk)
                    full_digest.update(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
            shards.append(
                {
                    "file": filename,
                    "size_bytes": written,
                    "sha256": shard_digest.hexdigest(),
                }
            )

    manifest = {
        "format_version": 1,
        "checkpoint_name": source.name,
        "size_bytes": source_size,
        "sha256": full_digest.hexdigest(),
        "max_shard_bytes": max_shard_bytes,
        "shards": shards,
    }
    (output_dir / "shard-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def join_shards(manifest_path: Path, output_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("Shard manifest contains no shard entries.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_digest = hashlib.sha256()
    total_size = 0
    try:
        with output_path.open("wb") as output_handle:
            for shard in shards:
                filename = str(shard["file"])
                if Path(filename).name != filename:
                    raise ValueError("Shard filenames must not contain directory paths.")
                source = manifest_path.parent / filename
                shard_digest = hashlib.sha256()
                shard_size = 0
                with source.open("rb") as shard_handle:
                    for chunk in iter(
                        lambda: shard_handle.read(COPY_BUFFER), b""
                    ):
                        output_handle.write(chunk)
                        shard_digest.update(chunk)
                        full_digest.update(chunk)
                        shard_size += len(chunk)
                if shard_size != int(shard["size_bytes"]):
                    raise ValueError("Shard size mismatch: " + filename)
                if shard_digest.hexdigest() != shard["sha256"]:
                    raise ValueError("Shard checksum mismatch: " + filename)
                total_size += shard_size
        if total_size != int(manifest["size_bytes"]):
            raise ValueError("Reassembled checkpoint size does not match manifest.")
        if full_digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Reassembled checkpoint checksum does not match manifest.")
    except Exception:
        output_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split_parser = commands.add_parser("split", help="split a checkpoint into release-sized chunks")
    split_parser.add_argument("--input", type=Path, required=True)
    split_parser.add_argument("--output-dir", type=Path, required=True)
    split_parser.add_argument("--max-shard-mib", type=int, default=8)
    split_parser.add_argument("--max-shards", type=int, default=990)
    join_parser = commands.add_parser("join", help="verify and reassemble checkpoint shards")
    join_parser.add_argument("--manifest", type=Path, required=True)
    join_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "split":
        manifest = split_checkpoint(
            args.input,
            args.output_dir,
            args.max_shard_mib * MIB,
            args.max_shards,
        )
        print(
            "Wrote {0} shard(s), {1} bytes total.".format(
                len(manifest["shards"]), manifest["size_bytes"]
            )
        )
    else:
        join_shards(args.manifest, args.output)
        print("Verified and reassembled checkpoint at " + str(args.output))


if __name__ == "__main__":
    main()
