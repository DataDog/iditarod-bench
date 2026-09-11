from pathlib import Path

import pandas as pd
import pytest
import torch

from baselines.config import load_config
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.trace_encoder.models.factory import (
    build_trace_encoder,
    encoder_dense_struct,
)
from baselines.trace_encoder.models.graph_encoders.factory import _REGISTRY

MODELS = (
    "gcn",
    "gin",
    "gatv2",
    "graphormer",
    "gt",
    "san",
    "dagnn",
    "dagformer",
    "pace",
)
ROOT = Path(__file__).resolve().parents[2]


def test_graph_registry_contains_only_retained_encoders():
    assert set(_REGISTRY) == set(MODELS)


@pytest.mark.parametrize("name", MODELS)
def test_graph_recipe_forward_backward_and_cache_roundtrip(name, tmp_path):
    torch.manual_seed(13)
    cfg = load_config(str(ROOT / "configs/tr/finetune" / f"{name}.yaml")).trace_encoder
    dataset = build_trace_dataset(cfg)
    spans = _spans()
    ids = ["trace-a", "trace-b"]
    dataset.fit(spans, train_ids=set(ids))
    samples = dict(dataset.build(spans, progress=False))
    model = build_trace_encoder(cfg, dataset.model_input_spec()).eval()
    batch = dataset.collate(
        [samples[tid] for tid in ids], dense_keep=encoder_dense_struct(cfg)
    )
    output = model(batch, ids)

    assert output.shape == (2, model.output_dim)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

    dataset.persist(iter(samples.items()), tmp_path)
    dataset.save_state(tmp_path)
    dataset.write_manifest(tmp_path)
    restored = build_trace_dataset(cfg)
    restored.attach(tmp_path)
    assert restored.cache_is_valid(tmp_path)
    assert restored.cache_fingerprint() == dataset.cache_fingerprint()
    restored_batch = restored.collate(
        restored.get_many(ids), dense_keep=encoder_dense_struct(cfg)
    )
    with torch.no_grad():
        torch.testing.assert_close(model(restored_batch, ids), output)


def _spans():
    return pd.DataFrame(
        {
            "trace_id": ["trace-a"] * 3 + ["trace-b"] * 3,
            "span_id": ["a0", "a1", "a2", "b0", "b1", "b2"],
            "parent_id": ["0", "a0", "a0", "0", "b0", "b1"],
            "service": ["api", "db", "worker"] * 2,
            "operation_name": ["request", "query", "process"] * 2,
            "resource_name": ["index", "table", "queue"] * 2,
            "status": ["ok", "error", "ok"] * 2,
            "span_kind": ["server", "client", "server"] * 2,
            "type": ["web", "sql", "worker"] * 2,
            "language": ["python"] * 6,
            "start_time": [0, 1, 2, 0, 3, 4],
            "duration": [10, 2, 3, 12, 6, 2],
        }
    )
