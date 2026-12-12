"""Create the next bounded architecture revision from the last release config."""

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.json"


def make_next_config(previous: dict[str, Any] | None) -> dict[str, Any]:
    if previous is None:
        return json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    config = dict(previous)
    old_layers = int(config.get("n_layer", 2))
    old_width = int(config.get("n_embd", 128))
    new_layers = old_layers
    new_width = old_width
    if old_layers < 16:
        new_layers = old_layers + 1
        note = "Added one decoder block ({0} -> {1}).".format(old_layers, new_layers)
    elif old_width < 384:
        new_width = min(384, old_width + 32)
        note = "Increased embedding width ({0} -> {1}).".format(old_width, new_width)
    else:
        note = "Architecture reached the configured capacity ceiling; retained dimensions."

    config["n_layer"] = new_layers
    config["n_embd"] = new_width
    config["n_head"] = int(config.get("n_head", 4))
    config["architecture_version"] = "1.0.0"
    config["architecture_revision"] = int(config.get("architecture_revision", 0)) + 1
    config["architecture_notes"] = note
    if config["n_embd"] % config["n_head"] != 0:
        raise ValueError("Architecture progression produced an invalid head dimension.")
    if config["n_layer"] > 16 or config["n_embd"] > 384:
        raise ValueError("Architecture progression exceeded its configured safety limits.")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previous = None
    if args.previous_config and args.previous_config.exists():
        previous = json.loads(args.previous_config.read_text(encoding="utf-8"))
    candidate = make_next_config(previous)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(candidate, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "Architecture revision {0}: {1} layers x {2} dimensions. {3}".format(
            candidate["architecture_revision"],
            candidate["n_layer"],
            candidate["n_embd"],
            candidate["architecture_notes"],
        )
    )


if __name__ == "__main__":
    main()
