from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

_AGGREGATIONS = frozenset({"sum", "mean", "max"})


class DeepSetTraceEncoder(nn.Module):
    """Encode a trace with the canonical ``rho(sum_i phi(span_i))`` decomposition."""

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 384,
        output_dim: int = 128,
        phi_num_layers: int = 4,
        rho_num_layers: int = 4,
        dropout: float = 0.1,
        aggregation: str = "sum",
    ) -> None:
        super().__init__()
        if aggregation not in _AGGREGATIONS:
            raise ValueError(
                "DeepSetTraceEncoder aggregation must be one of "
                f"{sorted(_AGGREGATIONS)}, got {aggregation!r}"
            )
        if phi_num_layers < 1 or rho_num_layers < 1:
            raise ValueError(
                "DeepSetTraceEncoder phi_num_layers and rho_num_layers must both be positive"
            )

        self._output_dim = output_dim
        self._aggregation = aggregation
        self.embed_layers = nn.ModuleList(
            nn.Embedding(vocab_size, embed_dim)
            for vocab_size in embed_vocab_sizes.values()
        )
        input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.phi = _build_mlp(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=phi_num_layers,
            dropout=dropout,
            activate_output=True,
        )
        self.rho = _build_mlp(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=rho_num_layers,
            dropout=dropout,
            activate_output=False,
        )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, batch: Batch, ids=None) -> torch.Tensor:
        _require_empty_edges(batch, type(self).__name__)
        span_embeddings = self.phi(self._span_features(batch))
        pooled = scatter(
            span_embeddings,
            batch.batch,
            dim=0,
            dim_size=batch.num_graphs,
            reduce=self._aggregation,
        )
        return self.rho(pooled)

    def _span_features(self, batch: Batch) -> torch.Tensor:
        embedded = [
            layer(batch.x_cat[:, i]) for i, layer in enumerate(self.embed_layers)
        ]
        return torch.cat([*embedded, batch.x_onehot, batch.x_num], dim=-1)


def _build_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_layers: int,
    dropout: float,
    activate_output: bool,
) -> nn.Sequential:
    dims = [input_dim, *([hidden_dim] * (num_layers - 1)), output_dim]
    layers: list[nn.Module] = []
    for index, (in_dim, out_dim) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(in_dim, out_dim))
        is_output = index == len(dims) - 2
        if not is_output or activate_output:
            layers.extend([nn.ReLU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)


def _require_empty_edges(batch: Batch, encoder_name: str) -> None:
    if batch.edge_index.numel() != 0:
        raise ValueError(
            f"{encoder_name} requires SetTraceDataset batches with an empty edge_index"
        )
