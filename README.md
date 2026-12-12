# LLM Experiment

A continuously expanding, from-scratch byte-level causal language model implemented in PyTorch.

## What this repository does

- Trains a compact decoder-only Transformer on fresh daily text from technical wikis and an open human conversation dataset.
- Warm-starts compatible model tensors and restores AdamW optimizer moments from the last successful release.
- Replays the previous release's fresh training corpus once, while older knowledge persists in the model weights.
- Advances the architecture conservatively on each successful daily run (depth first, then width), within an expanded 16-layer / 384-dimension architecture ceiling.
- Evaluates the candidate model and records its configuration, source provenance, dataset checksums, and metrics.
- Publishes every successful checkpoint as a dated GitHub Release. Model checkpoints are split into **8 MiB** verified shards and fresh training corpora into **1 MiB** verified chunks. Each release preflights its combined assets against GitHub's 1,000-asset-per-release ceiling.

The model is intentionally a small experiment, not a competitive general-purpose assistant. It learns next-byte continuation from its training corpus and may produce incoherent or factually incorrect text.

## Quick start

Requires Python 3.10+ and PyTorch. Install dependencies and fetch a small training corpus:

\`\`\`bash
python -m pip install -r requirements.txt
python -m llm_experiment.data --output-dir data --cache-dir data-cache
python -m llm_experiment.upgrade --output artifacts/model-config.json
python -m llm_experiment.train --data-dir data --config artifacts/model-config.json --output-dir artifacts
python -m llm_experiment.generate --checkpoint artifacts/model.pt --prompt "The history of"
\`\`\`

By default, the collector samples from these sources:

- **Wikipedia, Wikibooks, and Wikivoyage** — general reference, textbooks, and travel guides.
- **Gentoo Wiki** — Linux distribution administration, packages, and system internals. Its default content license is CC BY-SA 4.0 unless a page says otherwise.
- **Official NixOS Wiki** — Nix, NixOS configuration, packages, and declarative system management. Its content is licensed under MIT.
- **OpenAssistant Conversations (OASST1)** — a pinned, Apache-2.0 human conversation dataset. The collector uses English prompt/answer pairs and excludes deleted, synthetic, negatively reviewed, or explicitly flagged spam/PII/inappropriate/hate/sexual-content messages.

The OpenAssistant source file is pinned to a dataset revision and its downloaded bytes are SHA-256 hashed. The compressed file is cached locally; GitHub Actions also caches it between daily runs.

To select a subset, pass comma-separated source IDs:

\`\`\`bash
python -m llm_experiment.data --output-dir data --cache-dir data-cache --pages 5000 --sources wikipedia,gentoo,nixos,openassistant
\`\`\`

For a CPU-friendly local smoke run:

\`\`\`bash
python -m llm_experiment.train --data-dir data --config configs/default.json --output-dir artifacts --max-iters 20 --device cpu
\`\`\`

## Daily releases and continuous training

GitHub Actions runs every day at 04:17 UTC and can also be started manually from the Actions tab. Each run:

1. Collects up to 5,000 fresh wiki articles and OpenAssistant conversation pairs, then writes a page/message-level provenance manifest and train/validation SHA-256 hashes.
2. Saves the fresh training text as \`training-corpus.txt\` for the next cycle.
3. Downloads the latest successful release, verifies and reassembles its checkpoint shards, and loads all compatible model tensors.
4. Restores compatible AdamW optimizer slots by stable parameter name and tensor shape. New architecture parameters, or parameters whose shapes changed, start with fresh initialization/state.
5. Verifies the prior release's \`training-corpus.txt\` against its data-manifest checksum and replays that one-cycle corpus alongside the new data. Replayed page/message provenance is marked in the current manifest.
6. Trains and evaluates on the held-out split, captures key console output, then publishes the checkpoint with a release-page run report and training log. The report links to the matching GitHub Actions run and records metrics, source counts, the commit, and the previous release.

This is continuous **weight and optimizer-state training**, not a full uninterrupted process: each daily run starts a new process and optimizer object, then restores the saved AdamW moments. The previous run's fresh text is replayed once; older corpora are not all concatenated forever, because that would make daily training grow without bound. Their learned information remains in the model weights and optimizer state.

The first run after enabling resumable checkpoints may warm-start weights from an older release but cannot restore optimizer state or replay text if that release did not contain those assets. It writes both assets; subsequent runs restore/replay them.

## Data sources, Q&A, and licensing

The collector records each wiki's project, API endpoint, article URL, page ID, revision ID, source license notice, and license-policy URL. For OpenAssistant it records the dataset URL and pinned revision, prompt and answer message IDs, source file URL, and source-file SHA-256. User IDs are not copied into the manifest.

Source policies are not interchangeable. Wikipedia and the Wikibooks/Wikivoyage communities use Creative Commons/GFDL licensing regimes; Gentoo Wiki content is generally CC BY-SA 4.0; NixOS Wiki content is MIT; and the OASST1 dataset repository declares Apache-2.0. Individual pages, messages, imported excerpts, or embedded third-party material may have exceptions or additional attribution requirements. Review the source policy and page history links in \`data-manifest.json\` before redistributing text or a model.

Stack Exchange/Stack Overflow is **not** scraped by this pipeline. Its current Acceptable Use Policy restricts automated collection of Network content for developing, training, testing, or improving generative AI/ML systems unless express prior written consent has been obtained. A site's Creative Commons content license does not itself waive that separate use restriction. The collector therefore uses OASST1 for conversational prompt/answer material instead; Stack Exchange can be reconsidered if written permission or an explicitly approved data route is available.

## Resumable checkpoints and release files

Each new checkpoint contains the model weights, named AdamW optimizer state, training metadata, cumulative \`global_step\`, and checksums. The metrics file records validation loss, current-run steps, cumulative steps, parameter counts, warm-started tensors, and optimizer states restored/saved.

The release includes:

- Model checkpoint shards and the shard manifest
- Model configuration and training metrics
- Data provenance manifest and checksummed 1 MiB training-corpus chunks
- Model card
- Run report (shown in the release description and attached as RUN_REPORT.md), with a direct link to the matching Actions run
- training-run.log with captured unit-test, collection, replay, configuration, and training output

The packager writes model files in **8 MiB** chunks and the fresh text corpus in **1 MiB** chunks, with per-chunk and whole-file SHA-256 verification. It reserves room for the run report and training log, allows up to 1,000 combined release assets (including metadata), and stops before exceeding that cap. Releases are not deleted automatically; every successful daily run creates a new dated release, while failed training or validation creates none.

Shards contain real checkpoint bytes; the packager does **not** pad weights with meaningless data. The smaller 8 MiB part size makes multi-file checkpoints visible earlier while leaving ample headroom below GitHub's per-file limit. Reassemble and verify with:

\`\`\`bash
python -m llm_experiment.shards join --manifest shard-manifest.json --output model.pt
\`\`\`

## Reproducibility

Each release records the model configuration, seed, current and replayed source manifest, train/validation hashes, metrics, checkpoint hash, and optimizer continuation metadata. Daily runs use bounded compute settings; results can still vary across PyTorch versions and runner hardware.

## License

The source code in this repository is provided under the MIT License. This code license does not change the licenses of third-party training data.
