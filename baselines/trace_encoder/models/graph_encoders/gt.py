"""Graph Transformer trace encoder (Dwivedi & Bresson, arXiv 2012.09699).

Sparse multi-head attention over ``edge_index`` neighbours with Laplacian
eigenvector positional encoding. Configurable post-norm, FFN expansion 2x
hidden, clamped pre-softmax logits, no edge features.
"""

from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.utils import add_self_loops, softmax as pyg_softmax

_NORMALIZATIONS = ("batchnorm", "layernorm")


class GTTraceEncoder(nn.Module):
    """Graph Transformer trace encoder.

    Pipeline:
      - Linear-project span features and LapEig to ``hidden_dim``, then add
        (PE injected at input only, not at later layers).
      - L stacked ``_GTLayer`` with sparse attention + configurable post-norm + 2x FFN.
      - Sign-flip data augmentation on LapEig in training: one +/-1 vector per
        eigenvector column, drawn per batch and broadcast to every node.
      - Mean-pool readout.

    Edge features are dropped - traces carry no edge features.
    """

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 64,
        output_dim: int = 64,
        num_layers: int = 10,
        dropout: float = 0.0,
        num_heads: int = 8,
        lap_eig_k: int = 8,
        normalization: str = "batchnorm",
        # Accepted for builder/config-schema symmetry with other graph encoders.
        # GT has a single fixed readout (mean) and no virtual node. Raises on
        # any other value.
        use_vn: bool = False,
        pooling: str = "mean",
        **kwargs,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"GTTraceEncoder: hidden_dim={hidden_dim} must be divisible by "
                f"num_heads={num_heads}"
            )
        if use_vn or pooling != "mean":
            raise ValueError(
                "GTTraceEncoder requires use_vn=False and pooling='mean' "
                f"(mean-pool over nodes is the only supported readout). "
                f"Got use_vn={use_vn}, pooling={pooling!r}."
            )
        if lap_eig_k < 0:
            raise ValueError(f"lap_eig_k must be >= 0 (0 disables LapEig), got {lap_eig_k}")
        if normalization not in _NORMALIZATIONS:
            raise ValueError(
                f"GTTraceEncoder normalization must be one of {_NORMALIZATIONS}, got {normalization!r}"
            )

        self._output_dim = output_dim
        self._lap_eig_k = lap_eig_k

        # Node-feature embedding pipeline. No activation after the projection -
        # the input map is pure affine.
        self.embed_layers = nn.ModuleList([
            nn.Embedding(vocab_size, embed_dim) for vocab_size in embed_vocab_sizes.values()
        ])
        input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # LapEig projection: only built when lap_eig_k > 0.
        self.lap_eig_proj: Optional[nn.Linear]
        if lap_eig_k > 0:
            self.lap_eig_proj = nn.Linear(lap_eig_k, hidden_dim)
        else:
            self.lap_eig_proj = None

        self.layers = nn.ModuleList([
            _GTLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                normalization=normalization,
            )
            for _ in range(num_layers)
        ])
        # Thin output projection - the dual encoder applies its own head downstream.
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: Batch, ids=None) -> torch.Tensor:
        h = self._encode_nodes(batch)

        # LapEig PE: added at input only, with per-batch sign-flip during training.
        if self.lap_eig_proj is not None:
            if not hasattr(batch, "lap_eig") or batch.lap_eig is None:
                raise RuntimeError(
                    f"GTTraceEncoder was configured with lap_eig_k={self._lap_eig_k} > 0 "
                    "but the batch is missing 'lap_eig'. Set the matching lap_eig_k in the "
                    "trace-encoder config so GraphTraceDataset precomputes the field."
                )
            if batch.lap_eig.size(-1) < self._lap_eig_k:
                raise RuntimeError(
                    f"batch.lap_eig last dim={batch.lap_eig.size(-1)} smaller than the "
                    f"encoder's lap_eig_k={self._lap_eig_k}. Rebuild the cache with a higher "
                    "lap_eig_k or reduce the encoder's value."
                )
            pe = batch.lap_eig[:, : self._lap_eig_k].float()
            # LapEig sign-flip augmentation now lives in the SignFlip data transform (train dataset).
            h = h + self.lap_eig_proj(pe)

        edge_index = batch.edge_index
        for layer in self.layers:
            h = layer(h, edge_index)

        g = global_mean_pool(h, batch.batch)
        return self.output_proj(g)

    def _encode_nodes(self, batch: Batch) -> torch.Tensor:
        """Linear projection of categorical + one-hot + numerical features (no activation)."""
        parts = [emb(batch.x_cat[:, i]) for i, emb in enumerate(self.embed_layers)]
        if parts:
            x = torch.cat(parts + [batch.x_onehot, batch.x_num], dim=-1)
        else:
            x = torch.cat([batch.x_onehot, batch.x_num], dim=-1)
        return self.input_proj(x)


# =============================================================================
# Layer + attention
# =============================================================================


class _GTLayer(nn.Module):
    """One Graph Transformer layer (post-norm).

        h' = MHA(h, edge_index) -> +residual -> post-norm
        h  = FFN(h')            -> +residual -> post-norm

    Dropout placement (reference-faithful): one dropout inside ``_GTAttention``
    between the concat-heads reshape and the output projection, and one
    dropout between ``Linear(d, 2d) + ReLU`` and ``Linear(2d, d)`` in the FFN.
    FFN inner dim = 2 * hidden_dim, ReLU activation.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        normalization: str = "batchnorm",
    ) -> None:
        super().__init__()
        self.attn = _GTAttention(hidden_dim, num_heads, dropout)
        self.norm1 = _build_norm(normalization, hidden_dim)
        # Reference applies dropout once inside the FFN, between W_1 and W_2.
        # No dropout after W_2 before the residual.
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm2 = _build_norm(normalization, hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.norm1(h + self.attn(h, edge_index))
        h = self.norm2(h + self.ffn(h))
        return h


def _build_norm(normalization: str, hidden_dim: int) -> nn.Module:
    if normalization == "batchnorm":
        return nn.BatchNorm1d(hidden_dim)
    if normalization == "layernorm":
        return nn.LayerNorm(hidden_dim)
    raise ValueError(f"Unknown GT normalization: {normalization!r}")


class _GTAttention(MessagePassing):
    """Sparse multi-head attention restricted to ``edge_index`` neighbours.

        w_ij  = softmax_j ( (Q h_i . K h_j) / sqrt(d_head) )    over j in N(i)
        h_i'  = O . concat_h ( sum_j w_ij V h_j )

    Quirks worth flagging because they're non-default:
      - Scaling is ``sqrt(d_head)`` (per-head dim), not ``sqrt(d_model)``.
      - Pre-softmax logit clamped to ``[-5, +5]`` for numerical stability before
        ``pyg_softmax`` normalises (which does its own max-subtraction).
      - Q/K/V Linears have no bias; ``O`` has a bias.
      - No dropout on the attention weights themselves.
      - Self-loops are added at forward time so every node is in its own
        neighbourhood - keeps ``pyg_softmax`` well-defined when a node has no
        incoming edges (single-span traces would otherwise NaN).
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__(aggr="add", node_dim=0)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # Dropout applied on the concatenated head output BEFORE the output
        # projection, matching the reference implementation.
        self.out_dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = h.size(0)
        edge_index, _ = add_self_loops(edge_index, num_nodes=N)

        q = self.q_proj(h).view(N, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(N, self.num_heads, self.head_dim)
        v = self.v_proj(h).view(N, self.num_heads, self.head_dim)

        out = self.propagate(edge_index, q=q, k=k, v=v, size=(N, N))    # (N, H, Dh)
        out = out.reshape(N, self.num_heads * self.head_dim)
        out = self.out_dropout(out)
        return self.out_proj(out)

    def message(
        self,
        q_i: torch.Tensor,
        k_j: torch.Tensor,
        v_j: torch.Tensor,
        index: torch.Tensor,
        ptr: Optional[torch.Tensor],
        size_i: Optional[int],
    ) -> torch.Tensor:
        # Per-edge dot product, scaled by sqrt(d_head) and clamped to [-5, 5] before softmax.
        score = (q_i * k_j).sum(dim=-1) * self.scale                     # (E, H)
        score = score.clamp(-5.0, 5.0)
        alpha = pyg_softmax(score, index, ptr, size_i)                   # (E, H)
        return alpha.unsqueeze(-1) * v_j                                 # (E, H, Dh)
