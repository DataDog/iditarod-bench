"""Graphormer trace encoder (Ying et al., NeurIPS 2021, arXiv 2106.05234).

Three structural mechanisms layered on a pre-LN transformer:
  - Centrality: learnable in/out-degree embeddings summed onto node features.
  - Spatial bias: per-head learnable scalar indexed by undirected SPD, shared
    across layers, with separate slots for unreachable and batch padding.
  - [VNode]: a learnable token prepended to the sequence with a distinct
    per-head bias for every (VNode, ·) attention slot.

Edge encoding is dropped — traces have no edge features. SPD is precomputed by the
``SpatialPos`` transform during ``GraphTraceDataset`` build and read from
``batch.spatial_pos``. Sibling (not subclass)
of the MPNN encoders; the embedding plumbing is repeated standalone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from baselines.trace_encoder.data.transforms import (
    SPATIAL_POS_PADDING,
    SPATIAL_POS_UNREACHABLE,
)


class GraphormerTraceEncoder(nn.Module):
    """Graphormer trace encoder (Ying et al., NeurIPS 2021)."""

    # Dense (B, Nmax, Nmax) struct this encoder reads from the batch (forward reads
    # `batch.spatial_pos`). The chunked FD collate keeps only declared dense struct and drops the
    # rest; encoders that read no dense struct (GIN/GCN/...) leave this unset -> default frozenset().
    uses_dense_struct = frozenset({"spatial_pos"})

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_layers: int = 6,
        dropout: float = 0.1,
        num_heads: int = 8,
        attention_dropout: float = 0.1,
        ffn_dim: int | None = None,
        max_spatial_distance: int = 20,
        max_in_degree: int = 1,
        max_out_degree: int = 64,
        # Accepted for builder/config-schema symmetry with MPNN encoders;
        # Graphormer always uses its own [VNode] readout, so use_vn must be True
        # and pooling must be "vn".
        use_vn: bool = True,
        pooling: str = "vn",
        **kwargs,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"GraphormerTraceEncoder: hidden_dim={hidden_dim} must be divisible by "
                f"num_heads={num_heads}"
            )
        if not use_vn or pooling != "vn":
            raise ValueError(
                "GraphormerTraceEncoder requires use_vn=True and pooling='vn' "
                "(the paper's [VNode] readout is the only readout). "
                f"Got use_vn={use_vn}, pooling={pooling!r}."
            )

        self._output_dim = output_dim
        self._max_spatial_distance = max_spatial_distance
        self._max_in_degree = max_in_degree
        self._max_out_degree = max_out_degree
        ffn_dim = ffn_dim if ffn_dim is not None else hidden_dim

        # --- Node feature embeddings (same pipeline as the MPNN base) ---
        self.embed_layers = nn.ModuleList([
            nn.Embedding(vocab_size, embed_dim) for vocab_size in embed_vocab_sizes.values()
        ])
        input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Centrality. Embedding table is sized to (max_deg + 2): slots 0..max_deg
        # cover real degrees, slot max_deg+1 absorbs any clamp overflow.
        self.centrality_in = nn.Embedding(max_in_degree + 2, hidden_dim)
        self.centrality_out = nn.Embedding(max_out_degree + 2, hidden_dim)

        # Spatial bias: per-head scalar table, shared across layers.
        # Bin layout (max_spatial_distance + 3 slots, padding_idx = K+2):
        #   0..K       : real SPD (encoder clamps anything > K into bin K)
        #   K+1        : unreachable real-real pairs (learnable)
        #   K+2        : batch padding — locked at zero (padding_idx, gradient-blocked);
        #                row never affects output anyway because the attention mask
        #                drops padding keys before softmax.
        self._unreachable_bin = max_spatial_distance + 1
        self._padding_bin = max_spatial_distance + 2
        self.spatial_bias = nn.Embedding(
            max_spatial_distance + 3, num_heads, padding_idx=self._padding_bin,
        )

        # --- [VNode] ---
        # Learnable feature vector; a single per-head scalar covers every
        # (VNode, ·) and (·, VNode) attention slot, including the (VNode, VNode)
        # diagonal — the cleanest reading of the paper's distinct-scalar prescription.
        self.vnode_token = nn.Parameter(torch.empty(hidden_dim))
        self.vnode_bias = nn.Parameter(torch.empty(num_heads))

        # init (matches microsoft/Graphormer ``init_graphormer_params``)
        for emb in (self.centrality_in, self.centrality_out, self.spatial_bias):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        # nn.Embedding re-zeros padding_idx after the init call; re-zero defensively.
        with torch.no_grad():
            self.spatial_bias.weight[self._padding_bin].zero_()
        nn.init.normal_(self.vnode_token, mean=0.0, std=0.02)
        nn.init.normal_(self.vnode_bias, mean=0.0, std=0.02)

        # --- L Graphormer layers (pre-LN MHA + FFN, FFN inner = ffn_dim) ---
        self.layers = nn.ModuleList([
            _GraphormerLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
                attention_dropout=attention_dropout,
            )
            for _ in range(num_layers)
        ])

        # --- Final LN + output projection on the [VNode] vector ---
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: Batch, ids=None) -> torch.Tensor:
        # 1) Per-node features → hidden_dim
        h = self._encode_nodes(batch)

        # 2) Centrality encoding. Clamp into the embedding range; the last slot
        #    absorbs any out-of-range degrees so we never index OOB.
        in_deg = batch.in_degree.clamp(max=self._max_in_degree + 1)
        out_deg = batch.out_degree.clamp(max=self._max_out_degree + 1)
        h = h + self.centrality_in(in_deg) + self.centrality_out(out_deg)

        # 3) Densify per-graph: (B, N, d), (B, N) padding mask. ``batch.spatial_pos``
        #    is already dense ``(B, N, N)`` int16 (built by ``TraceCollator``), so we
        #    only need to match its trailing dim.
        h_dense, real_mask = to_dense_batch(h, batch.batch, max_num_nodes=batch.spatial_pos.size(-1))

        # 4) Map raw stored SPD → embedding-table bin indices (real / unreachable / padding).
        spd_bins = self._spd_to_bins(batch.spatial_pos)

        # 5) Prepend [VNode] → (B, N+1, d)
        B = h_dense.size(0)
        vnode = self.vnode_token.view(1, 1, -1).expand(B, 1, -1)
        h_full = torch.cat([vnode, h_dense], dim=1)
        full_mask = F.pad(real_mask, (1, 0), value=True)  # VNode is always valid

        # 6) Attention bias (B, H, N+1, N+1)
        attn_bias = self._build_attn_bias(spd_bins, full_mask, h_full.dtype)

        # 7) L Graphormer layers
        for layer in self.layers:
            h_full = layer(h_full, attn_bias)

        # 8) Readout: [VNode] vector (position 0)
        z = self.final_ln(h_full[:, 0, :])
        return self.output_proj(z)

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _encode_nodes(self, batch: Batch) -> torch.Tensor:
        parts = [emb(batch.x_cat[:, i]) for i, emb in enumerate(self.embed_layers)]
        if parts:
            x = torch.cat(parts + [batch.x_onehot, batch.x_num], dim=-1)
        else:
            x = torch.cat([batch.x_onehot, batch.x_num], dim=-1)
        return F.relu(self.input_proj(x))

    def _spd_to_bins(self, spd: torch.Tensor) -> torch.Tensor:
        """Map stored SPD sentinels + finite distances to ``spatial_bias`` bin indices.

        Input is the dense ``(B, N, N)`` int16 / int tensor from ``TraceCollator``:
            distance ≥ 0                — real (clamp to K)
            SPATIAL_POS_UNREACHABLE     — real-real pair with no path
            SPATIAL_POS_PADDING         — off-graph batch padding (collator-written)

        Output is ``(B, N, N) long`` in ``[0, K+2]``:
            0..K   — real SPD, clamped at K
            K+1    — unreachable (learnable bin)
            K+2    — padding (frozen padding_idx; embedding row stays zero)
        """
        K = self._max_spatial_distance
        spd_long = spd.long()
        # Clamp finite distances; negative sentinels survive ``min=None``
        # but get rewritten by the two ``where`` calls below.
        bins = spd_long.clamp(min=0, max=K)
        unreachable_mask = spd_long == SPATIAL_POS_UNREACHABLE
        padding_mask = spd_long == SPATIAL_POS_PADDING
        bins = torch.where(unreachable_mask, torch.full_like(bins, self._unreachable_bin), bins)
        bins = torch.where(padding_mask, torch.full_like(bins, self._padding_bin), bins)
        return bins

    def _build_attn_bias(
        self,
        spd_bins: torch.Tensor,
        full_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compose (B, H, N+1, N+1) bias from spatial table + VNode scalars + key mask."""
        H = self.vnode_bias.numel()

        # spatial_bias is indexed by bins in [0, K+2]; spd_bins already lives there.
        real_bias = self.spatial_bias(spd_bins).permute(0, 3, 1, 2)  # (B, H, N, N)

        # Pad (1, 0) on the last two dims to insert the VNode row/col at index 0.
        # Initial VNode rows/cols are zero (from F.pad's default) before we overwrite.
        attn_bias = F.pad(real_bias, (1, 0, 1, 0), value=0.0)  # (B, H, N+1, N+1)
        attn_bias[:, :, 0, :] = self.vnode_bias.view(1, H, 1)
        attn_bias[:, :, :, 0] = self.vnode_bias.view(1, H, 1)

        # Mask out padded keys with the dtype's most-negative finite value so
        # autocast (fp16/bf16) doesn't produce NaNs (a true -inf could). Each
        # query row still attends to at least the VNode key (always valid) +
        # its own graph's real nodes, so softmax is well-defined.
        neg = torch.finfo(dtype).min
        key_mask = full_mask[:, None, None, :]  # (B, 1, 1, N+1)
        attn_bias = attn_bias.masked_fill(~key_mask, neg)
        return attn_bias


class _GraphormerLayer(nn.Module):
    """One pre-LN Graphormer layer.

        h' = MultiHeadAttention( LN(h), attn_bias ) + h
        h  = FFN( LN(h') )                          + h'

    FFN inner-dim defaults to hidden_dim — the paper deliberately drops the
    standard 4·d ratio to save parameters with no measurable accuracy loss.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        attention_dropout: float,
    ) -> None:
        super().__init__()
        self.attn_ln = nn.LayerNorm(hidden_dim)
        self.attn = _MultiHeadSelfAttention(hidden_dim, num_heads, attention_dropout)
        self.attn_dropout = nn.Dropout(dropout)

        self.ffn_ln = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        h = h + self.attn_dropout(self.attn(self.attn_ln(h), attn_bias))
        h = h + self.ffn_dropout(self.ffn(self.ffn_ln(h)))
        return h


class _MultiHeadSelfAttention(nn.Module):
    """Plain multi-head self-attention with an additive per-head (B, H, L, L) bias.

    Implemented explicitly (not via ``nn.MultiheadAttention``) because Graphormer
    adds a *per-pair, per-head* additive bias that the stock module doesn't expose
    cleanly. Roughly:

        Q, K, V = h W_Q, h W_K, h W_V                          (B, L, d)
        scores  = (Q · K^T) / sqrt(d_head)  +  attn_bias       (B, H, L, L)
        out     = softmax(scores) · V                          (B, L, d)
    """

    def __init__(self, hidden_dim: int, num_heads: int, attention_dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(attention_dropout)

    def forward(self, h: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, _ = h.shape
        H, Dh = self.num_heads, self.head_dim

        qkv = self.qkv(h).view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4)  # (3, B, H, L, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]                                 # each (B, H, L, Dh)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale       # (B, H, L, L)
        scores = scores + attn_bias
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(weights, v).transpose(1, 2).reshape(B, L, H * Dh)
        return self.out_proj(out)
