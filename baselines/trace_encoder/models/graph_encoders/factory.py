import torch.nn as nn

from baselines.trace_encoder.models.graph_encoders.dagformer import DAGformerTraceEncoder
from baselines.trace_encoder.models.graph_encoders.dagnn import DAGNNTraceEncoder
from baselines.trace_encoder.models.graph_encoders.graphormer import GraphormerTraceEncoder
from baselines.trace_encoder.models.graph_encoders.gt import GTTraceEncoder
from baselines.trace_encoder.models.graph_encoders.mpnn import (
    GATv2TraceEncoder,
    GCNTraceEncoder,
    GINTraceEncoder,
)
from baselines.trace_encoder.models.graph_encoders.pace import PACETraceEncoder
from baselines.trace_encoder.models.graph_encoders.san import SANTraceEncoder

_REGISTRY: dict[str, type[nn.Module]] = {
    "gcn": GCNTraceEncoder,
    "gin": GINTraceEncoder,
    "gatv2": GATv2TraceEncoder,
    "graphormer": GraphormerTraceEncoder,
    "gt": GTTraceEncoder,
    "san": SANTraceEncoder,
    "dagnn": DAGNNTraceEncoder,
    "dagformer": DAGformerTraceEncoder,
    "pace": PACETraceEncoder,
}


def build_graph_encoder(
    model_name: str,
    embed_vocab_sizes: dict[str, int],
    embed_dim: int,
    onehot_total_dim: int,
    n_numerical: int,
    hidden_dim: int,
    output_dim: int,
    num_layers: int,
    dropout: float,
    use_vn: bool,
    pooling: str,
    freeze: bool = False,
    extra_args: dict | None = None,
) -> nn.Module:
    """Factory for graph trace encoders. ``model_name`` must be a key of ``_REGISTRY``."""
    cls = _REGISTRY.get(model_name)
    if cls is None:
        raise ValueError(f"Unknown GNN model: {model_name!r}. Valid: {sorted(_REGISTRY)}")
    encoder = cls(
        embed_vocab_sizes=embed_vocab_sizes,
        embed_dim=embed_dim,
        onehot_total_dim=onehot_total_dim,
        n_numerical=n_numerical,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        dropout=dropout,
        use_vn=use_vn,
        pooling=pooling,
        **(extra_args or {}),
    )
    if freeze:
        for p in encoder.parameters():
            p.requires_grad_(False)
        encoder.eval()
    return encoder


def graph_encoder_dense_struct(model_name: str) -> frozenset[str]:
    """Dense per-graph attributes consumed by ``model_name`` during forward."""
    cls = _REGISTRY.get(model_name)
    if cls is None:
        raise ValueError(f"Unknown GNN model: {model_name!r}. Valid: {sorted(_REGISTRY)}")
    return frozenset(getattr(cls, "uses_dense_struct", frozenset()))
