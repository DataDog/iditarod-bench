from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.utils import degree, to_dense_batch


class PACETraceEncoder(nn.Module):
    """PACE (Dong et al., ICML 2022) trace encoder — reachability-masked parallel Transformer over the v*-augmented span tree.

    ``d_model = hidden_dim`` (the transformer width); the node-feature stream and the ``dag2seq`` PE
    each produce ``ninp = hidden_dim // 2`` and are concatenated. Faithful details: one-hot canonical
    PE with Xavier(gain 1.414) MLP, transitive-closure ancestor mask with self-loops + ``-inf`` fill,
    scale ``1/sqrt(head_dim)``, POST-LayerNorm blocks, ``ff_mult``x FFN (1x = faithful). LayerNorm
    only (no BatchNorm) => DDP-safe; every parameter runs on every graph => no unused-param guard.
    """

    # Dense (B, Nmax, Nmax) struct this encoder reads from the batch (forward reads `batch.pace_reach`).
    # Declared so the chunked FD collate keeps + densifies it instead of dropping it (see graph.py).
    uses_dense_struct = frozenset({"pace_reach"})

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_vn: bool = False,
        pooling: str = "mean",
        num_heads: int = 8,
        max_n: int = 1001,
        ff_mult: int = 1,
        **kwargs,
    ) -> None:
        super().__init__()
        if use_vn:
            raise ValueError(
                "PACETraceEncoder does not support use_vn=True (it has its own virtual super-sink readout)"
            )
        if pooling != "mean":
            raise ValueError(
                "PACETraceEncoder readout is the virtual super-sink, not a node pool; "
                f"set pooling='mean' (got {pooling!r})."
            )
        if hidden_dim % 2 != 0:
            raise ValueError(f"PACETraceEncoder: hidden_dim={hidden_dim} must be even (d_model = 2*ninp)")
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"PACETraceEncoder: hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        if max_n < 2:
            raise ValueError(f"PACETraceEncoder: max_n={max_n} must be >= 2 (one real node + virtual sink)")

        self._output_dim = output_dim
        self.max_n = max_n
        d_model = hidden_dim
        ninp = hidden_dim // 2

        # Node-feature embedding -> ninp (pure affine, no activation - transformer convention, as GT).
        self.embed_layers = nn.ModuleList(
            [nn.Embedding(vocab_size, embed_dim) for vocab_size in embed_vocab_sizes.values()]
        )
        raw_input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.input_proj = nn.Linear(raw_input_dim, ninp)

        # dag2seq PE (reference GNNposEncoding): [one-hot canonical index ‖ predecessor-sum] -> MLP -> ninp.
        self.pe_w1 = nn.Parameter(torch.empty(2 * max_n, d_model))   # 2*max_n -> 2*ninp (== d_model)
        self.pe_w2 = nn.Parameter(torch.empty(d_model, ninp))        # 2*ninp  -> ninp
        nn.init.xavier_uniform_(self.pe_w1, gain=1.414)
        nn.init.xavier_uniform_(self.pe_w2, gain=1.414)
        self.pe_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            _PACELayer(d_model=d_model, num_heads=num_heads, dropout=dropout, ff_dim=ff_mult * d_model)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(d_model, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: Batch, ids=None) -> Tensor:
        self._check_inputs(batch)
        h = torch.cat([self._encode_nodes(batch), self._dag2seq(batch)], dim=-1)  # (N, d_model)

        h_dense, node_mask = to_dense_batch(h, batch.batch)        # (B, Nmax, d), (B, Nmax) bool
        keep = self._keep_mask(batch)                              # (B, Nmax, Nmax) bool
        for layer in self.layers:
            h_dense = layer(h_dense, keep)

        # Readout: v* is each graph's LAST node (appended by PaceVirtualSink) -> dense position num_nodes-1.
        lengths = node_mask.sum(dim=1)                             # (B,) nodes per graph (incl. v*)
        B = h_dense.size(0)
        g = h_dense[torch.arange(B, device=h_dense.device), lengths - 1]   # (B, d_model)
        return self.output_proj(g)

    def _dag2seq(self, batch: Batch) -> Tensor:
        """dag2seq PE (paper Eqs. 1-2). ``x`` = one-hot canonical index; ``a[v]`` = sum over edges
        ``(u -> v)`` of ``x[u]`` (sparse gather: one parent for real nodes, all leaves for ``v*``);
        then ``[x ‖ a] -> ReLU(W1) -> W2``."""
        idx = batch.pace_canon_idx
        x = F.one_hot(idx, num_classes=self.max_n).float()         # (N, max_n)
        a = torch.zeros_like(x)
        ei = batch.edge_index
        if ei.numel():
            a.index_add_(0, ei[1], x[ei[0]])                       # predecessor aggregation
        pe_in = torch.cat([x, a], dim=-1)                          # (N, 2*max_n)
        pe = self.pe_dropout(F.relu(pe_in @ self.pe_w1))
        pe = self.pe_dropout(pe @ self.pe_w2)
        return pe                                                  # (N, ninp)

    def _keep_mask(self, batch: Batch) -> Tensor:
        """Attention keep-mask: ``reach[q,k]`` (``k`` reaches ``q`` => ``k`` is an ancestor of ``q``,
        or ``k == q``) OR the full ``Nmax`` identity. The identity covers padded query rows so no
        softmax row is fully masked (NaN-safe), and is a no-op on real rows (``reach`` has the
        diagonal already)."""
        reach = batch.pace_reach                                   # (B, Nmax, Nmax) bool (densified in collate)
        nmax = reach.size(1)
        eye = torch.eye(nmax, dtype=torch.bool, device=reach.device).unsqueeze(0)
        return reach | eye

    def _encode_nodes(self, batch: Batch) -> Tensor:
        parts = [emb(batch.x_cat[:, i]) for i, emb in enumerate(self.embed_layers)]
        if parts:
            x = torch.cat(parts + [batch.x_onehot, batch.x_num], dim=-1)
        else:
            x = torch.cat([batch.x_onehot, batch.x_num], dim=-1)
        return self.input_proj(x)

    def _check_inputs(self, batch: Batch) -> None:
        if getattr(batch, "pace_canon_idx", None) is None or getattr(batch, "pace_reach", None) is None:
            raise RuntimeError(
                "PACETraceEncoder requires precomputed pace_canon_idx / pace_reach on the batch; "
                "set compute_pace_struct=True in the graph encoder config."
            )
        if batch.pace_reach.dim() != 3:
            raise RuntimeError(
                "PACETraceEncoder expects a dense (B, N, N) pace_reach; GraphTraceDataset.collate "
                "densifies the flat per-graph reachability - did collate run?"
            )
        # The readout reads each graph's LAST node as v*; verify it is the unique out-degree-0 sink.
        ei = batch.edge_index
        if ei.numel():
            out_deg = degree(ei[0], batch.num_nodes, dtype=torch.long)
            if bool((out_deg[batch.ptr[1:] - 1] != 0).any()):
                raise RuntimeError(
                    "PACETraceEncoder: a graph's last node is not the virtual super-sink "
                    "(out-degree != 0); rebuild the cache with compute_pace_struct=True."
                )


class _PACELayer(nn.Module):
    """One PACE Transformer block: reachability-masked multi-head self-attention then FFN, both
    POST-LayerNorm (the reference ``TransformerEncoder_layer`` order: residual -> norm). Attention
    scale is ``1/sqrt(head_dim)`` (the paper's ``/d`` is a typo)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float, ff_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model),
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Xavier on the attention projections, zero bias (reference MultiHeadAttention._reset_parameters).
        for lin in (self.q, self.k, self.v, self.out_proj):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, h: Tensor, keep: Tensor) -> Tensor:
        h = self.norm1(h + self.dropout1(self._attention(h, keep)))   # residual -> norm (post-LN)
        h = self.norm2(h + self.dropout2(self.ffn(h)))
        return h

    def _attention(self, h: Tensor, keep: Tensor) -> Tensor:
        B, N, _ = h.shape
        H, Dh = self.num_heads, self.head_dim
        Q = self.q(h).view(B, N, H, Dh)
        K = self.k(h).view(B, N, H, Dh)
        V = self.v(h).view(B, N, H, Dh)
        score = torch.einsum("bqhd,bkhd->bqkh", Q, K) * self.scale     # (B, N, N, H)
        score = score.masked_fill(~keep.unsqueeze(-1), float("-inf"))  # block non-ancestor keys
        attn = self.attn_dropout(torch.softmax(score, dim=2))          # over keys k; self-loop => no NaN row
        out = torch.einsum("bqkh,bkhd->bqhd", attn, V).reshape(B, N, H * Dh)
        return self.out_proj(out)
