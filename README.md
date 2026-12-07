# LLM Experiment

A small, from-scratch byte-level causal language model implemented in PyTorch.

## What this repository does

- Trains a compact decoder-only Transformer on a fresh daily sample from English Wikipedia, Wikibooks, and Wikivoyage.
- Warm-starts parameters whose names and shapes still match the previous release, so new layers can be added without discarding all learned weights.
- Advances the architecture conservatively on each successful daily run (depth first, then width), within explicit size limits.
- Evaluates the candidate model and records its configuration, dataset provenance, and metrics.
- Publishes model checkpoints as GitHub Release assets, split into files no larger than **900 MiB**.

The model is intentionally a small experiment, not a competitive general-purpose assistant. It learns next-byte continuation from its training corpus and may produce incoherent or factually incorrect text.

## Quick start

Requires Python 3.10+ and PyTorch. Install dependencies and fetch a small training corpus:

```bash
python -m pip install -r requirements.txt
python -m llm_experiment.data --output-dir data
python -m llm_experiment.upgrade --output artifacts/model-config.json
python -m llm_experiment.train --data-dir data --config artifacts/model-config.json --output-dir artifacts
python -m llm_experiment.generate --checkpoint artifacts/model.pt --prompt "The history of"
```

By default, the collector rotates across all configured English-language sources:

- **Wikipedia** — general encyclopedia articles.
- **Wikibooks** — textbooks and manuals.
- **Wikivoyage** — travel guides.

To select a subset, pass comma-separated source IDs:

```bash
python -m llm_experiment.data --output-dir data --pages 30 --sources wikipedia,wikibooks
```

For a CPU-friendly local smoke run:

```bash
python -m llm_experiment.train --data-dir data --config configs/default.json --output-dir artifacts --max-iters 20 --device cpu
```

## Daily releases

GitHub Actions runs every day at 04:17 UTC and can also be started manually from the Actions tab. Each run:

1. Fetches a fresh sample from English Wikipedia, Wikibooks, and Wikivoyage through their MediaWiki APIs. Collection rotates among the selected sources and can continue if one source is temporarily unavailable.
2. Derives the next bounded architecture configuration from the previous successful release.
3. Warm-starts compatible tensors from the previous release, trains on the new sample, and evaluates on a held-out split.
4. Writes a model card and provenance manifest, then publishes the checkpoint and metadata to a dated GitHub Release.

The workflow only creates a release after the training and validation steps succeed. The workflow does not rewrite its own source code. Architecture upgrades are deliberately limited to a versioned configuration progression so they are inspectable and reproducible.

## Release files and weight shards

The checkpoint is split into sequential binary chunks of at most 900 MiB. The release includes `model-00001-of-000NN.bin`, `shard-manifest.json`, `model-config.json`, `metrics.json`, `data-manifest.json`, and `MODEL_CARD.md`.

A small model may fit in one shard much smaller than 1 GB. The packager does **not** pad weights with meaningless bytes; it only creates additional shards when the real checkpoint needs them. The manifest contains exact byte sizes and SHA-256 checksums. Reassemble and verify with:

```bash
python -m llm_experiment.shards join --manifest shard-manifest.json --output model.pt
```

## Data and licensing

Training text is retrieved from English Wikipedia, Wikibooks, and Wikivoyage using their MediaWiki Action APIs. The manifest records the source project, API endpoint, page title, canonical URL, page ID, latest revision ID, source license notice, and project license-policy URL for every fetched page. It also records SHA-256 checksums for the train and validation text files.

The projects have different licensing policies: Wikipedia text is generally CC BY-SA 4.0; Wikibooks text is generally dual-licensed under CC BY-SA 4.0 and the GNU Free Documentation License; and Wikivoyage written contributions are generally CC BY-SA 4.0 or a compatible license. Individual pages can contain exceptions, imported text, or third-party material with different terms. Review the linked page histories, license notices, and source policies before redistributing a dataset or model. The manifest helps locate attribution information but does not replace those checks.

## Reproducibility

Each release records the model configuration, training parameters, random seed, source-page manifest, validation loss, and checkpoint checksum. The daily workflow uses a fixed seed and bounded compute settings; results can still vary across PyTorch versions and runner hardware.

## License

The source code in this repository is provided under the MIT License. This code license does not change the licenses of third-party training data.
