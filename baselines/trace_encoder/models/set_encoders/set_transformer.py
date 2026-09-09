from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch


class SetTransformerTraceEncoder(nn.Module):
    """Encode span interactions with ISAB blocks and pool them with one PMA seed."""

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 128,
        num_isab_layers: int = 4,
        dropout: float = 0.1,
        num_heads: int = 8,
        num_inducing_points: int = 32,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        if num_heads < 1 or hidden_dim % num_heads != 0:
            raise ValueError(
                f"SetTransformerTraceEncoder hidden_dim ({hidden_dim}) must be a positive "
                f"multiple of num_heads ({num_heads})"
            )
        if num_inducing_points < 1:
            raise ValueError(
                "SetTransformerTraceEncoder num_inducing_points must be >= 1, "
                f"got {num_inducing_points}"
            )
        if num_isab_layers < 1:
            raise ValueError(
                "SetTransformerTraceEncoder num_isab_layers must be >= 1, "
                f"got {num_isab_layers}"
            )

        self._output_dim = output_dim
        self.embed_layers = nn.ModuleList(
            nn.Embedding(vocab_size, embed_dim)
            for vocab_size in embed_vocab_sizes.values()
        )
        input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.encoder = nn.ModuleList(
            _ISAB(hidden_dim, num_heads, num_inducing_points, layer_norm, dropout)
            for _ in range(num_isab_layers)
        )
        self.pma = _PMA(
            hidden_dim, num_heads, num_seeds=1, layer_norm=layer_norm, dropout=dropout
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, batch: Batch, ids=None) -> torch.Tensor:
        _require_empty_edges(batch)
        span_embeddings = self.input_proj(self._span_features(batch))
        dense, mask = to_dense_batch(
            span_embeddings,
            batch.batch,
            batch_size=batch.num_graphs,
        )
        output = span_embeddings.new_zeros(batch.num_graphs, self._output_dim)
        nonempty = mask.any(dim=1)
        if bool(nonempty.any()):
            encoded = dense[nonempty]
            padding_mask = ~mask[nonempty]
            for layer in self.encoder:
                encoded = layer(encoded, key_padding_mask=padding_mask)
            pooled = self.pma(encoded, key_padding_mask=padding_mask).squeeze(1)
            output[nonempty] = self.output_proj(pooled)
        return output

    def _span_features(self, batch: Batch) -> torch.Tensor:
        embedded = [
            layer(batch.x_cat[:, i]) for i, layer in enumerate(self.embed_layers)
        ]
        return torch.cat([*embedded, batch.x_onehot, batch.x_num], dim=-1)


class _ISAB(nn.Module):
    """Induced Set Attention Block with ``O(n * num_inducing)`` attention cost."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_inducing: int,
        layer_norm: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(1, num_inducing, dim))
        nn.init.xavier_uniform_(self.inducing)
        self.inducing_to_set = _MAB(dim, num_heads, layer_norm, dropout)
        self.set_to_inducing = _MAB(dim, num_heads, layer_norm, dropout)

    def forward(
        self,
        values: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inducing = self.inducing_to_set(
            self.inducing.expand(values.size(0), -1, -1),
            values,
            key_padding_mask=key_padding_mask,
        )
        return self.set_to_inducing(values, inducing)


class _PMA(nn.Module):
    """Pooling by Multihead Attention with learnable seed vectors."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_seeds: int,
        layer_norm: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.seeds)
        self.mab = _MAB(dim, num_heads, layer_norm, dropout)

    def forward(
        self,
        values: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.mab(
            self.seeds.expand(values.size(0), -1, -1),
            values,
            key_padding_mask=key_padding_mask,
        )


class _MAB(nn.Module):
    """Set Transformer multihead-attention block with row-wise feed-forward residual."""

    def __init__(
        self, dim: int, num_heads: int, layer_norm: bool, dropout: float
    ) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feed_forward = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.norm1 = nn.LayerNorm(dim) if layer_norm else nn.Identity()
        self.norm2 = nn.LayerNorm(dim) if layer_norm else nn.Identity()

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attended, _ = self.attention(
            queries,
            keys,
            keys,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        hidden = self.norm1(queries + attended)
        return self.norm2(hidden + self.feed_forward(hidden))


def _require_empty_edges(batch: Batch) -> None:
    if batch.edge_index.numel() != 0:
        raise ValueError(
            "SetTransformerTraceEncoder requires SetTraceDataset batches with an empty edge_index"
        )
