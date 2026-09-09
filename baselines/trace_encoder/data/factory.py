from __future__ import annotations

from typing import Any

from baselines.trace_encoder.data.dataset import TraceDataset
from baselines.trace_encoder.data.graph import GraphTraceDataset
from baselines.trace_encoder.data.language import LanguageTraceDataset
from baselines.trace_encoder.data.set import SetTraceDataset
from baselines.trace_encoder.data.vector.dataset import VectorTraceDataset

_DATASETS: dict[str, type[TraceDataset]] = {
    "graph": GraphTraceDataset,
    "vector": VectorTraceDataset,
    "language": LanguageTraceDataset,
    "set": SetTraceDataset,
}


def build_trace_dataset(cfg: Any) -> TraceDataset:
    """A ``TraceEncoderConfig`` -> the matching ``TraceDataset``, keyed by ``cfg.encoder_type``."""
    try:
        dataset_cls = _DATASETS[cfg.encoder_type]
    except KeyError:
        raise ValueError(
            f"Unknown encoder_type {cfg.encoder_type!r}; known: {sorted(_DATASETS)}."
        ) from None
    return dataset_cls.from_config(cfg)
