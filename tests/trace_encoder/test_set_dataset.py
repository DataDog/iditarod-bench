import pandas as pd
import torch
from torch_geometric.data import Batch

from baselines.config import TraceEncoderConfig
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.trace_encoder.data.set import SetTraceDataset


def test_set_dataset_builds_and_persists_empty_edge_batches(tmp_path) -> None:
    config = _config()
    dataset = build_trace_dataset(config)
    spans = _spans()
    dataset.fit(spans, train_ids={"trace-a", "trace-b"})
    samples = list(dataset.build(spans, progress=False))

    assert isinstance(dataset, SetTraceDataset)
    assert all(sample.edge_index.shape == (2, 0) for _, sample in samples)
    assert all(
        set(sample.keys()) == {"x_cat", "x_onehot", "x_num", "edge_index", "num_nodes"}
        for _, sample in samples
    )

    dataset.persist(iter(samples), tmp_path)
    dataset.save_state(tmp_path)
    dataset.write_manifest(tmp_path)

    assert (tmp_path / "sets.db").exists()
    assert not (tmp_path / "graphs.db").exists()
    assert (tmp_path / "set_vocab.json").exists()
    assert (tmp_path / "set_manifest.json").exists()

    attached = build_trace_dataset(config)
    attached.attach(tmp_path)
    batch = attached.collate(
        [attached.get_by_id("trace-a"), attached.get_by_id("trace-b")]
    )

    assert isinstance(batch, Batch)
    assert batch.num_graphs == 2
    assert batch.edge_index.shape == (2, 0)
    assert batch.batch.tolist() == [0, 0, 1]
    assert attached.cache_is_valid(tmp_path)


def test_set_dataset_cache_fingerprint_has_no_graph_structure() -> None:
    fingerprint = build_trace_dataset(_config()).cache_fingerprint()

    assert "undirected" not in fingerprint
    assert "centrality" not in fingerprint
    assert "spatial" not in fingerprint
    assert "lap" not in fingerprint


def _config() -> TraceEncoderConfig:
    return TraceEncoderConfig(
        encoder_type="set",
        model_name="deepset",
        hidden_dim=384,
        output_dim=128,
        phi_num_layers=4,
        rho_num_layers=4,
        aggregation="sum",
        embed_features=["service"],
        embed_dim=4,
        onehot_features=["status"],
        numerical_features=["duration"],
        numerical_normalization=["log1p"],
    )


def _spans() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trace_id": ["trace-a", "trace-a", "trace-b"],
            "service": ["api", "db", "worker"],
            "status": ["ok", "error", "ok"],
            "duration": [1.0, 2.0, 3.0],
        }
    )
