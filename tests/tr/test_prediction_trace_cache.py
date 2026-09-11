from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch import nn
from torch_geometric.data import Batch, Data

from baselines.config import load_config
from baselines.tr import dual_encoder
from baselines.tr.dataset import TRBatch
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.trace_encoder.models.factory import build_trace_encoder, encoder_dense_struct


def test_prediction_trace_cache_encodes_only_unique_language_traces(
    monkeypatch,
) -> None:
    model, trace_encoder = _build_model(monkeypatch, use_prediction_trace_cache=True)
    first = _language_batch(
        [("trace-a", [10, 11]), ("trace-b", [20]), ("trace-a", [10, 11])]
    )
    second = _language_batch([("trace-b", [20]), ("trace-c", [30, 31])])

    model.on_predict_start()
    cached_scores = torch.cat(
        [model.predict_step(first, 0), model.predict_step(second, 1)]
    )

    assert trace_encoder.call_ids == [["t:trace-a", "t:trace-b"], ["t:trace-c"]]
    assert set(model._prediction_trace_cache) == {"trace-a", "trace-b", "trace-c"}

    uncached_model, uncached_trace_encoder = _build_model(
        monkeypatch,
        use_prediction_trace_cache=False,
    )
    uncached_scores = torch.cat(
        [
            uncached_model.predict_step(first, 0),
            uncached_model.predict_step(second, 1),
        ]
    )

    assert uncached_trace_encoder.call_ids == [
        ["t:trace-a", "t:trace-b", "t:trace-a"],
        ["t:trace-b", "t:trace-c"],
    ]
    torch.testing.assert_close(cached_scores, uncached_scores)


def test_prediction_trace_cache_is_scoped_to_one_predict_call(monkeypatch) -> None:
    model, trace_encoder = _build_model(monkeypatch, use_prediction_trace_cache=True)
    batch = _language_batch([("trace-a", [10])])

    model.on_predict_start()
    model.predict_step(batch, 0)
    model.on_predict_end()
    model.on_predict_start()
    model.predict_step(batch, 0)

    assert trace_encoder.call_ids == [["t:trace-a"], ["t:trace-a"]]


def test_prediction_graph_batch_subset_preserves_dense_graph_attributes() -> None:
    graphs = [
        Data(
            x=torch.tensor([[index], [index + 1]]),
            edge_index=torch.tensor([[0], [1]]),
            spatial_pos=torch.arange(4),
            pace_reach=torch.ones(4, dtype=torch.bool),
        )
        for index in (0, 10, 20)
    ]
    batch = Batch.from_data_list(graphs)
    batch.spatial_pos = torch.arange(12).reshape(3, 2, 2)
    batch.pace_reach = torch.ones(3, 2, 2, dtype=torch.bool)

    subset = dual_encoder.TRDualEncoder._prediction_graph_batch_subset(batch, [0, 2])

    assert subset.num_graphs == 2
    torch.testing.assert_close(subset.x, torch.tensor([[0], [1], [20], [21]]))
    torch.testing.assert_close(subset.spatial_pos, batch.spatial_pos[[0, 2]])
    torch.testing.assert_close(subset.pace_reach, batch.pace_reach[[0, 2]])
    assert batch.spatial_pos.shape == (3, 2, 2)  # Subsetting never mutates the input.


@pytest.fixture(params=["pace", "graphormer"])
def unequal_graphs(request):
    root = Path(__file__).resolve().parents[2]
    name = request.param
    cfg = load_config(root / f"configs/tr/finetune/{name}.yaml").trace_encoder
    cfg.gnn_hidden_dim = cfg.gnn_output_dim = 16
    cfg.gnn_num_layers = 1
    cfg.gnn_dropout = 0.0
    cfg.gnn_extra_args["num_heads"] = 2
    if name == "pace":
        cfg.gnn_extra_args["max_n"] = 8
        counts = [1, 3]  # PACE adds a virtual sink to each graph.
    else:
        cfg.gnn_extra_args.update(ffn_dim=16, attention_dropout=0.0)
        counts = [2, 4]
    spans = pd.DataFrame([
        dict(trace_id=tid, span_id=f"{tid}-{i}",
             parent_id="0" if i == 0 else f"{tid}-{i - 1}",
             service="api", operation_name="op", resource_name="res", status="ok",
             span_kind="server", type="web", language="python", start_time=i, duration=10-i)
        for tid, n in zip(["small", "large"], counts)
        for i in range(n)
    ])
    dataset = build_trace_dataset(cfg)
    dataset.fit(spans, train_ids={"small", "large"})
    samples = dict(dataset.build(spans, progress=False))

    def collate(ids):
        return dataset.collate([samples[tid] for tid in ids], dense_keep=encoder_dense_struct(cfg))

    torch.manual_seed(13)
    encoder = build_trace_encoder(cfg, dataset.model_input_spec()).eval()
    return encoder, collate, "pace_reach" if name == "pace" else "spatial_pos"


@pytest.mark.parametrize("indices", [[0], [1, 0]])
def test_prediction_graph_batch_subset_matches_recollated_forward(unequal_graphs, indices):
    encoder, collate, attr = unequal_graphs
    batch = collate(["small", "large"])
    original = batch.clone()
    assert (batch.ptr[1:] - batch.ptr[:-1]).tolist() == [2, 4]
    subset = dual_encoder.TRDualEncoder._prediction_graph_batch_subset(batch, indices)
    control = collate([["small", "large"][i] for i in indices])
    torch.testing.assert_close(getattr(subset, attr), getattr(control, attr))
    with torch.no_grad():
        torch.testing.assert_close(encoder(subset), encoder(control))
        torch.testing.assert_close(encoder(subset), encoder(batch)[indices])
    for key in original.keys():
        if isinstance(original[key], torch.Tensor):
            torch.testing.assert_close(batch[key], original[key])


def test_prediction_trace_cache_skips_largest_graph_with_forward_parity(monkeypatch, unequal_graphs):
    encoder, collate, attr = unequal_graphs
    # Only the query tower is a stub. The graph trace tower and collation are real.
    monkeypatch.setattr(dual_encoder, "build_language_encoder", lambda *a, **kw: _CountingEncoder())
    model = dual_encoder.TRDualEncoder(encoder_type="graph", use_embedding_cache=False)
    model.trace_encoder = encoder
    model.trace_projection = nn.Linear(encoder.output_dim, 2)
    model.eval()
    seen = []
    handle = encoder.register_forward_pre_hook(
        lambda module, args: seen.append((args[0].num_nodes, tuple(getattr(args[0], attr).shape)))
    )
    first = _language_batch([("large", [1])])._replace(trace_batch=collate(["large"]))
    second = _language_batch([("small", [1]), ("large", [1]), ("small", [1])])
    second = second._replace(trace_batch=collate(second.trace_ids))
    with torch.no_grad():
        model.on_predict_start()
        cached = torch.cat([model.predict_step(first, 0), model.predict_step(second, 1)])
        assert seen == [(4, (1, 4, 4)), (2, (1, 2, 2))]
        assert set(model._prediction_trace_cache) == {"small", "large"}
        handle.remove()
        model.hparams.use_prediction_trace_cache = False
        uncached = torch.cat([model.predict_step(first, 0), model.predict_step(second, 1)])
    torch.testing.assert_close(cached, uncached)
    assert getattr(second.trace_batch, attr).shape == (3, 4, 4)


def test_prediction_subset_preserves_vector_and_set_batches():
    vectors = torch.arange(12).reshape(3, 4)
    torch.testing.assert_close(
        dual_encoder.TRDualEncoder._prediction_batch_subset(vectors, [2, 0]),
        vectors[[2, 0]],
    )
    sets = Batch.from_data_list(
        [
            Data(
                x_num=torch.full((n, 2), float(i)),
                num_nodes=n,
                edge_index=torch.zeros((2, 0), dtype=torch.long),
            )
            for i, n in enumerate([2, 5, 3])
        ]
    )
    subset = dual_encoder.TRDualEncoder._prediction_batch_subset(sets, [2, 0])
    assert subset.num_graphs == 2 and subset.num_nodes == 5
    assert subset.edge_index.shape == (2, 0)
    torch.testing.assert_close(
        subset.x_num, torch.cat([sets.to_data_list()[i].x_num for i in [2, 0]])
    )


def _build_model(
    monkeypatch,
    *,
    use_prediction_trace_cache: bool,
) -> tuple[dual_encoder.TRDualEncoder, "_CountingEncoder"]:
    encoders = []

    def build_encoder(*_args, **_kwargs):
        encoder = _CountingEncoder()
        encoders.append(encoder)
        return encoder

    monkeypatch.setattr(dual_encoder, "build_language_encoder", build_encoder)
    model = dual_encoder.TRDualEncoder(
        use_embedding_cache=False,
        use_prediction_trace_cache=use_prediction_trace_cache,
        shared_weights=False,
        hidden_dims=None,
    )
    return model, encoders[0]


def _language_batch(traces: list[tuple[str, list[int]]]) -> TRBatch:
    trace_ids = [trace_id for trace_id, _ in traces]
    chunk_values = [value for _, values in traces for value in values]
    chunks_per_doc = [len(values) for _, values in traces]
    size = len(traces)
    return TRBatch(
        query_batch={
            "input_ids": torch.arange(1, size + 1).reshape(size, 1),
            "attention_mask": torch.ones((size, 1), dtype=torch.long),
        },
        trace_batch={
            "input_ids": torch.tensor(chunk_values).reshape(-1, 1),
            "attention_mask": torch.ones((len(chunk_values), 1), dtype=torch.long),
            "chunks_per_doc": chunks_per_doc,
            "chunk_lengths": torch.ones(len(chunk_values), dtype=torch.long),
        },
        labels=torch.zeros(size),
        mask=torch.ones(size, dtype=torch.bool),
        query_ids=[f"query-{index}" for index in range(size)],
        trace_ids=trace_ids,
        taxonomies=["taxonomy"] * size,
    )


class _CountingEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(hidden_size=2)
        self.call_ids: list[list[str] | None] = []

    @property
    def output_dim(self) -> int:
        return 2

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        ids: list[str] | None = None,
    ) -> torch.Tensor:
        self.call_ids.append(ids)
        values = batch["input_ids"][:, 0].float()
        if "chunks_per_doc" in batch:
            pooled = []
            offset = 0
            for chunk_count in batch["chunks_per_doc"]:
                pooled.append(values[offset : offset + chunk_count].mean())
                offset += chunk_count
            values = torch.stack(pooled)
        return torch.stack([values, values + 1], dim=-1) + self.anchor
