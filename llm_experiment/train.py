"""Train the byte-level Transformer and save a resumable checkpoint."""

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .model import ByteLanguageModel, ModelConfig


def read_tokens(path: Path) -> torch.Tensor:
    raw = path.read_bytes()
    if not raw:
        raise ValueError("Training data file is empty: " + str(path))
    # Avoid materializing a Python integer object for every byte in large corpora.
    # Convert the byte buffer directly to a compact uint8 view, then widen once for
    # embedding lookup indices.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dtype=torch.long)


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if data.numel() <= block_size + 1:
        raise ValueError("Corpus must contain more than block_size + 1 bytes.")
    starts = torch.randint(data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[index : index + block_size] for index in starts])
    y = torch.stack([data[index + 1 : index + block_size + 1] for index in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: ByteLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    batches: int = 12,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for label, dataset in (("train", train_data), ("validation", val_data)):
        losses = []
        for _ in range(batches):
            x, y = get_batch(dataset, batch_size, block_size, device)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Model did not return a loss.")
            losses.append(float(loss.item()))
        results[label + "_loss"] = sum(losses) / len(losses)
    model.train()
    return results


def load_compatible_weights(
    model: ByteLanguageModel,
    checkpoint_path: Path,
    checkpoint_data: dict[str, Any] | None = None,
) -> tuple[int, int]:
    checkpoint = checkpoint_data or torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    old_state = checkpoint.get("model_state_dict", {})
    current_state = model.state_dict()
    compatible = {
        key: value
        for key, value in old_state.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    if not compatible:
        print("No previous tensors matched the candidate architecture; training from scratch.")
        return 0, len(current_state)
    model.load_state_dict(compatible, strict=False)
    return len(compatible), len(current_state) - len(compatible)


def optimizer_state_by_name(
    model: ByteLanguageModel,
    optimizer: torch.optim.Optimizer,
) -> dict[str, dict[str, Any]]:
    """Serialize optimizer slots by stable parameter name, not transient numeric IDs."""
    result: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        state = optimizer.state.get(parameter)
        if not state:
            continue
        saved: dict[str, Any] = {}
        for key, value in state.items():
            saved[key] = value.detach().cpu().clone() if torch.is_tensor(value) else value
        result[name] = saved
    return result


def restore_optimizer_state_by_name(
    model: ByteLanguageModel,
    optimizer: torch.optim.Optimizer,
    saved_state: dict[str, Any] | None,
) -> int:
    """Restore AdamW slots only when the parameter name and tensor shapes still match."""
    if not isinstance(saved_state, dict):
        return 0
    parameters = dict(model.named_parameters())
    restored = 0
    for name, parameter_state in saved_state.items():
        parameter = parameters.get(name)
        if parameter is None or not isinstance(parameter_state, dict):
            continue
        normalized: dict[str, Any] = {}
        compatible = True
        for key, value in parameter_state.items():
            if torch.is_tensor(value):
                if key != "step" and value.ndim > 0 and value.shape != parameter.shape:
                    compatible = False
                    break
                normalized[key] = (
                    value.detach().clone().cpu()
                    if key == "step"
                    else value.detach().clone().to(parameter.device)
                )
            else:
                normalized[key] = value
        if compatible and normalized:
            optimizer.state[parameter] = normalized
            restored += 1
    return restored


def checkpoint_global_step(checkpoint: dict[str, Any] | None) -> int:
    if not isinstance(checkpoint, dict):
        return 0
    training = checkpoint.get("training", {})
    if not isinstance(training, dict):
        return 0
    return max(0, int(training.get("global_step", training.get("steps", 0))))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_training(
    data_dir: Path,
    config_path: Path,
    output_dir: Path,
    max_iters: int = 300,
    batch_size: int = 8,
    eval_interval: int = 100,
    seed: int = 1337,
    device_name: str = "auto",
    previous_checkpoint: Path | None = None,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    config_values = json.loads(config_path.read_text(encoding="utf-8"))
    config = ModelConfig.from_mapping(config_values)
    train_data = read_tokens(data_dir / "train.txt")
    val_data = read_tokens(data_dir / "val.txt")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

    model = ByteLanguageModel(config).to(device)
    previous_payload: dict[str, Any] | None = None
    if previous_checkpoint is not None and previous_checkpoint.exists():
        previous_payload = torch.load(
            previous_checkpoint, map_location="cpu", weights_only=True
        )
        warm_started, skipped_tensors = load_compatible_weights(
            model, previous_checkpoint, previous_payload
        )
    else:
        warm_started, skipped_tensors = 0, len(model.state_dict())

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95)
    )
    optimizer_restored = 0
    previous_global_step = checkpoint_global_step(previous_payload)
    if previous_payload is not None:
        optimizer_restored = restore_optimizer_state_by_name(
            model, optimizer, previous_payload.get("optimizer_state_by_name")
        )
    global_step = previous_global_step
    print(
        "Warm-started {0} tensors; restored optimizer state for {1} parameter(s); "
        "starting at global step {2}.".format(
            warm_started, optimizer_restored, global_step
        )
    )

    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            current_metrics = estimate_loss(
                model,
                train_data,
                val_data,
                batch_size,
                config.block_size,
                device,
            )
            print(
                "step {0:4d} (global {1:6d}) | train {2:.4f} | validation {3:.4f}".format(
                    step,
                    global_step + step,
                    current_metrics["train_loss"],
                    current_metrics["validation_loss"],
                )
            )
        x, y = get_batch(train_data, batch_size, config.block_size, device)
        _, loss = model(x, y)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("Training loss became non-finite; refusing to publish.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    global_step += max_iters
    final_metrics = estimate_loss(
        model, train_data, val_data, batch_size, config.block_size, device
    )
    if not math.isfinite(final_metrics["validation_loss"]):
        raise RuntimeError("Validation loss is non-finite; refusing to publish.")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "model.pt"
    portable_state = {
        key: value.detach().cpu() for key, value in model.state_dict().items()
    }
    dataset_manifest = data_dir / "data-manifest.json"
    data_manifest_sha = (
        sha256_file(dataset_manifest) if dataset_manifest.exists() else None
    )
    checkpoint = {
        "config": config_values,
        "model_state_dict": portable_state,
        "optimizer_state_by_name": optimizer_state_by_name(model, optimizer),
        "training": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "steps": max_iters,
            "global_step": global_step,
            "previous_global_step": previous_global_step,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "learning_rate": 3e-4,
            "warm_started_tensors": warm_started,
            "new_or_shape_changed_tensors": skipped_tensors,
            "optimizer_state_parameters_restored": optimizer_restored,
            "optimizer_state_parameters_saved": len(
                optimizer_state_by_name(model, optimizer)
            ),
            "data_manifest_sha256": data_manifest_sha,
        },
    }
    torch.save(checkpoint, checkpoint_path)
    metrics = {
        **final_metrics,
        "steps": max_iters,
        "global_step": global_step,
        "previous_global_step": previous_global_step,
        "batch_size": batch_size,
        "seed": seed,
        "device": str(device),
        "parameter_count": model.parameter_count(),
        "architecture_revision": int(config_values.get("architecture_revision", 0)),
        "warm_started_tensors": warm_started,
        "new_or_shape_changed_tensors": skipped_tensors,
        "optimizer_state_parameters_restored": optimizer_restored,
        "optimizer_state_parameters_saved": len(
            checkpoint["optimizer_state_by_name"]
        ),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "data_manifest_sha256": data_manifest_sha,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("Saved {0} parameters to {1}".format(model.parameter_count(), checkpoint_path))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--previous-checkpoint", type=Path)
    args = parser.parse_args()
    if args.max_iters < 1 or args.batch_size < 1 or args.eval_interval < 1:
        parser.error("Iteration, batch, and evaluation counts must be positive.")
    run_training(
        args.data_dir,
        args.config,
        args.output_dir,
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        seed=args.seed,
        device_name=args.device,
        previous_checkpoint=args.previous_checkpoint,
    )


if __name__ == "__main__":
    main()
