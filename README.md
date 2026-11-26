# LLM Experiment

A small, from-scratch byte-level causal language model implemented in PyTorch.

## What this repository does

- Trains a compact decoder-only Transformer on a fresh weekly sample of Wikipedia article text.
- Warm-starts parameters whose names and shapes still match the previous release, so new layers can be added without discarding all learned weights.
- Advances the architecture conservatively on each successful weekly run (depth first, then width), within explicit size limits.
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

For a CPU-friendly local smoke run:

```bash
python -m llm_experiment.train --data-dir data --config configs/default.json --output-dir artifacts --max-iters 20 --device cpu
```

## Weekly releases

GitHub Actions runs every Monday at 04:17 UTC and can also be started manually from the Actions tab. Each run:

1. Fetches a new random sample of Wikipedia articles through the Wikimedia API.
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

Training text is retrieved from Wikipedia using the Wikimedia MediaWiki API. Wikipedia text is generally available under the Creative Commons Attribution-ShareAlike license (CC BY-SA); individual pages may carry additional attribution requirements. Each run writes page titles, canonical URLs, page IDs, retrieval date, and the applicable source-license notice into `data-manifest.json`. Review the source terms and attribution obligations before redistributing a model trained on a given release's data.

## Reproducibility

Each release records the model configuration, training parameters, random seed, source-page manifest, validation loss, and checkpoint checksum. The weekly workflow uses a fixed seed and bounded compute settings; results can still vary across PyTorch versions and runner hardware.

## License

The source code in this repository is provided under the MIT License. This code license does not change the licenses of third-party training data.
