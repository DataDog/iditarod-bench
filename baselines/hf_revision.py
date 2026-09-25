"""Immutable public HF snapshots shared by model weights and tokenizers."""

HF_REVISIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "Qwen/Qwen3-Embedding-4B": "5cf2132abc99cad020ac570b19d031efec650f2b",
    "google/embeddinggemma-300m": "57c266a740f537b4dc058e1b0cda161fd15afa75",
}


def pinned_revision(model_id: str) -> str:
    """Reject unsupported remote identifiers before any HF I/O."""
    try:
        return HF_REVISIONS[model_id]
    except KeyError as exc:
        raise ValueError(f"Remote model {model_id!r} has no pinned revision") from exc
