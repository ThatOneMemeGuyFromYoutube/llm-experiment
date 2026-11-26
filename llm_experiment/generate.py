"""Generate text from a trained checkpoint."""

import argparse
from pathlib import Path

import torch

from .model import ByteLanguageModel, ModelConfig


@torch.no_grad()
def generate(
    checkpoint_path: Path,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    device_name: str = "auto",
) -> str:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")
    if max_new_tokens < 0 or top_k < 0:
        raise ValueError("Token limits cannot be negative.")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_name == "auto"
        else torch.device(device_name)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    config = ModelConfig.from_mapping(checkpoint["config"])
    model = ByteLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    token_ids = torch.tensor(
        list(prompt.encode("utf-8")), dtype=torch.long, device=device
    ).unsqueeze(0)
    if token_ids.size(1) == 0:
        token_ids = torch.zeros((1, 1), dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        context = token_ids[:, -config.block_size :]
        logits, _ = model(context)
        next_logits = logits[:, -1, :] / temperature
        if top_k > 0:
            count = min(top_k, next_logits.size(-1))
            threshold = torch.topk(next_logits, count).values[:, -1, None]
            next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
        probabilities = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        token_ids = torch.cat((token_ids, next_token), dim=1)

    return bytes(token_ids[0].tolist()).decode("utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    print(
        generate(
            args.checkpoint,
            args.prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.device,
        )
    )


if __name__ == "__main__":
    main()
