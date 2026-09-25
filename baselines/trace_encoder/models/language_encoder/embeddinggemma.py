"""EmbeddingGemma's pretrained output projections, without a SentenceTransformer runtime."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn

EMBEDDINGGEMMA_REVISIONS = {
    "google/embeddinggemma-300m": "57c266a740f537b4dc058e1b0cda161fd15afa75",
}


def load_embeddinggemma_head(model_path: str, dtype: torch.dtype) -> nn.Sequential:
    """Load the two shipped linear layers from a pinned HF snapshot or local directory."""
    if dtype == torch.float16:
        raise ValueError("EmbeddingGemma requires float32 or bfloat16, not float16")
    layers = []
    for folder in ("2_Dense", "3_Dense"):
        config = json.loads(_model_file(model_path, f"{folder}/config.json").read_text())
        if config["activation_function"] != "torch.nn.modules.linear.Identity":
            raise ValueError(f"Unexpected EmbeddingGemma activation in {folder}: {config}")
        layer = nn.Linear(config["in_features"], config["out_features"], bias=config["bias"])
        weights = load_file(str(_model_file(model_path, f"{folder}/model.safetensors")))
        layer.load_state_dict({key.removeprefix("linear."): value for key, value in weights.items()})
        layers.append(layer)
    return nn.Sequential(*layers).to(dtype=dtype)


def _model_file(model_path: str, filename: str) -> Path:
    if Path(model_path).is_dir():
        return Path(model_path) / filename
    try:
        revision = EMBEDDINGGEMMA_REVISIONS[model_path]
    except KeyError as exc:
        raise ValueError(f"Remote EmbeddingGemma model {model_path!r} has no pinned revision") from exc
    return Path(hf_hub_download(repo_id=model_path, filename=filename, revision=revision))
