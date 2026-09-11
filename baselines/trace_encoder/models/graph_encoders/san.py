"""SAN (Kreuzer et al., NeurIPS 2021, arXiv:2106.03893).

Full-graph transformer with Learned Positional Encoding (LPE) and
gamma-weighted dual attention over real (tree) and virtual (all-pairs) edges.

Key design choices for traces:
  - No true edge features (traces have none); E1/E2 are single learnable vectors.
  - Requires make_undirected=True and lap_eig_k > 0 in the trace-encoder config.
"""

from typing import Literal

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils import to_dense_adj, to_dense_batch


class SANTraceEncoder(nn.Module):
    """SAN trace encoder.

    Pipeline:
      - Linear-project span features to (hidden_dim - lpe_dim), concat LPE output.
      - LPE sub-network: TransformerEncoder over (lambda, phi) pairs -> (N, lpe_dim).
      - L stacked _SANLayer: dense dual-projection attention + configurable post-norm + FFN.
      - Mean or sum readout (both tested in paper; tuned per dataset).

    Sign-flip augmentation on eigenvectors during training.
    """

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 128,
        num_layers: int = 10,
        dropout: float = 0.0,
        num_heads: int = 8,
        lap_eig_k: int = 10,
        lpe_layers: int = 2,
        lpe_dim: int = 8,
        lpe_heads: int = 4,
        gamma: float = 1e-5,
        norm: Literal["batchnorm", "layernorm"] = "batchnorm",
        use_vn: bool = False,
        pooling: Literal["mean", "sum"] = "mean",  # both tested in paper (Fig. 9)
        **kwargs,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"SANTraceEncoder: hidden_dim={hidden_dim} must be divisible by "
                f"num_heads={num_heads}"
            )
        if lpe_dim % lpe_heads != 0:
            raise ValueError(
                f"SANTraceEncoder: lpe_dim={lpe_dim} must be divisible by "
                f"lpe_heads={lpe_heads}"
            )
        if lpe_dim >= hidden_dim:
            raise ValueError(
                f"SANTraceEncoder: lpe_dim={lpe_dim} must be < hidden_dim={hidden_dim} "
                "(node projection dimension = hidden_dim - lpe_dim must be > 0)"
            )
        if lap_eig_k <= 0:
            raise ValueError(f"SANTraceEncoder requires lap_eig_k > 0, got {lap_eig_k}")
        if use_vn:
            raise ValueError("SANTraceEncoder does not support use_vn=True.")
        if pooling not in ("mean", "sum"):
            raise ValueError(
                f"SANTraceEncoder pooling must be 'mean' or 'sum', got {pooling!r}."
            )
        if norm not in ("batchnorm", "layernorm"):
            raise ValueError(
                "SANTraceEncoder norm must be 'batchnorm' or 'layernorm', "
                f"got {norm!r}."
            )

        self._output_dim = output_dim
        self._lap_eig_k = lap_eig_k
        self._pooling = pooling

        self.embed_layers = nn.ModuleList([
            nn.Embedding(vocab_size, embed_dim) for vocab_size in embed_vocab_sizes.values()
        ])
        raw_input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.node_proj = nn.Linear(raw_input_dim, hidden_dim - lpe_dim)

        self.lpe_sub = _LPESubNetwork(
            m=lap_eig_k, lpe_dim=lpe_dim, lpe_layers=lpe_layers,
            lpe_heads=lpe_heads, dropout=dropout,
        )

        self.layers = nn.ModuleList([
            _SANLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                gamma=gamma,
                norm=norm,
            )
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, batch: Batch, ids=None) -> torch.Tensor:
        # Validate required SAN fields
        for field in ("lap_eig", "lap_eigvals", "lap_eig_n_valid"):
            if not hasattr(batch, field) or getattr(batch, field) is None:
                raise RuntimeError(
                    f"SANTraceEncoder requires batch.{field} but it is missing. "
                    "Rebuild the cache with lap_eig_k > 0 in the trace-encoder config "
                    "(GraphTraceDataset produces lap_eig / lap_eigvals / lap_eig_n_valid)."
                )
        if batch.lap_eig.size(-1) < self._lap_eig_k:
            raise RuntimeError(
                f"batch.lap_eig last dim={batch.lap_eig.size(-1)} < encoder "
                f"lap_eig_k={self._lap_eig_k}. Rebuild with a higher lap_eig_k."
            )

        h = self._encode_nodes(batch)

        # LapEig sign-flip augmentation now lives in the SignFlip data transform (train dataset,
        # per-graph) — kept out of the forward.
        lap_eig = batch.lap_eig[:, : self._lap_eig_k].float()
        lpe = self.lpe_sub(lap_eig, batch.lap_eigvals, batch.lap_eig_n_valid, batch.batch)
        h = torch.cat([h, lpe], dim=-1)

        for layer in self.layers:
            h = layer(h, batch)

        pool = global_mean_pool if self._pooling == "mean" else global_add_pool
        g = pool(h, batch.batch)
        return self.output_proj(g)

    def _encode_nodes(self, batch: Batch) -> torch.Tensor:
        parts = [emb(batch.x_cat[:, i]) for i, emb in enumerate(self.embed_layers)]
        if parts:
            x = torch.cat(parts + [batch.x_onehot, batch.x_num], dim=-1)
        else:
            x = torch.cat([batch.x_onehot, batch.x_num], dim=-1)
        return self.node_proj(x)


# =============================================================================
# LPE sub-network
# =============================================================================


class _LPESubNetwork(nn.Module):
    """Learned Positional Encoding transformer (Section 3.1).

    For each node, treats the m eigenpairs (lambda_i, phi_{i,j}) as a sequence of
    length m, projects to lpe_dim, runs a TransformerEncoder, then sums over
    the m dimension to produce a fixed-size per-node embedding.

    Nodes are the batch dimension (batch_first=True).
    """

    def __init__(
        self, m: int, lpe_dim: int, lpe_layers: int, lpe_heads: int, dropout: float
    ) -> None:
        super().__init__()
        self.m = m
        self.linear_in = nn.Linear(2, lpe_dim)  # [lambda, phi] -> lpe_dim
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=lpe_dim,
            nhead=lpe_heads,
            dim_feedforward=4 * lpe_dim,
            dropout=dropout,
            batch_first=True,  # input shape: (N_total, m, lpe_dim)
        )
        # enable_nested_tensor=False: nested tensor optimisation fails when some
        # sequences are fully masked (n_valid=0), which is common for single-node
        # traces.
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=lpe_layers, enable_nested_tensor=False
        )

    def forward(
        self,
        lap_eig: torch.Tensor,      # (N_total, k) eigenvectors (possibly sign-flipped)
        lap_eigvals: torch.Tensor,  # (N_total, k) eigenvalues
        lap_eig_n_valid: torch.Tensor,  # (B,) valid cols per graph
        batch_idx: torch.Tensor,    # (N_total,) graph membership
    ) -> torch.Tensor:
        m = self.m
        device = lap_eig.device

        # Build (N_total, m, 2): row i = [lambda_i, phi_{i,j}]
        lpe_in = torch.stack([
            lap_eigvals[:, :m].float(),
            lap_eig[:, :m].float(),
        ], dim=-1)  # (N_total, m, 2)

        # Project each [lambda, phi] pair to lpe_dim
        lpe_in = self.linear_in(lpe_in)  # (N_total, m, lpe_dim)

        # Padding mask: (N_total, m) - True for columns beyond n_valid_g
        n_valid_per_node = lap_eig_n_valid[batch_idx]           # (N_total,)
        mask = (
            torch.arange(m, device=device).unsqueeze(0)
            >= n_valid_per_node.unsqueeze(1)
        )  # (N_total, m) True = padding

        # Zero-fill padded positions before transformer (avoids NaN propagation)
        lpe_in = lpe_in.masked_fill(mask.unsqueeze(-1), 0.0)

        # Run transformer (src_key_padding_mask prevents padded keys from being attended to)
        lpe_out = self.transformer(lpe_in, src_key_padding_mask=mask)  # (N_total, m, lpe_dim)

        # Zero-mask padded output positions; nan_to_num handles fully-masked nodes
        # (n_valid=0 -> all keys masked -> softmax(-inf) -> NaN in transformer output)
        lpe_out = lpe_out.masked_fill(mask.unsqueeze(-1), 0.0)
        lpe_out = torch.nan_to_num(lpe_out, nan=0.0)

        # Sum over sequence dimension
        lpe = lpe_out.sum(dim=1)  # (N_total, lpe_dim)

        # Explicitly zero nodes with no valid eigenpairs (single-node / edgeless graphs)
        all_masked = (n_valid_per_node == 0).unsqueeze(1)
        return lpe.masked_fill(all_masked, 0.0)


# =============================================================================
# Transformer layer
# =============================================================================


class _SANLayer(nn.Module):
    """One SAN transformer layer (post-norm, Eq. 3-6).

        h' = DualAttention(h)  -> +residual -> configured norm
        h  = FFN(h')           -> +residual -> configured norm

    Attention is dense (all N_g^2 pairs per graph), split into real (tree edges +
    self-loops) and virtual (all remaining pairs) sets. Paper gamma formula:
    two separate softmaxes scaled by 1/(1+gamma) and gamma/(1+gamma).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        gamma: float,
        norm: Literal["batchnorm", "layernorm"] = "batchnorm",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.gamma = gamma

        # Dual Q/K projections (no bias)
        self.q1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.q2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v  = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Edge type embeddings: one learnable vector per type, always at index 0
        self.e1 = nn.Embedding(1, hidden_dim)  # real edges
        self.e2 = nn.Embedding(1, hidden_dim)  # virtual edges

        self.out_dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.bn1 = _build_norm(norm, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.bn2 = _build_norm(norm, hidden_dim)

    def forward(self, h: torch.Tensor, batch: Batch) -> torch.Tensor:
        h = self.bn1(h + self._attention(h, batch))
        h = self.bn2(h + self.ffn(h))
        return h

    def _attention(self, h: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Dense batched dual-projection attention (paper Eq. 4-5).

        Builds per-graph dense ``(B, N, N, H)`` attention with ``to_dense_batch``;
        padded keys receive zero softmax mass, which isolates graphs from one
        another (no cross-graph attention). Correctness is covered by the SAN test
        suite (forward shape/finiteness, no cross-graph leakage, gamma weight
        normalisation, single-node and mixed-validity batches).
        """
        H, Dh = self.num_heads, self.head_dim
        e1_vec = self.e1.weight[0].view(H, Dh)  # (H, Dh)
        e2_vec = self.e2.weight[0].view(H, Dh)

        # (B, N, d) dense node features + (B, N) mask, True for real (non-pad) nodes.
        h_dense, node_mask = to_dense_batch(h, batch.batch)
        B, N, _ = h_dense.shape

        Q1 = self.q1(h_dense).view(B, N, H, Dh)
        K1 = self.k1(h_dense).view(B, N, H, Dh)
        Q2 = self.q2(h_dense).view(B, N, H, Dh)
        K2 = self.k2(h_dense).view(B, N, H, Dh)
        V = self.v(h_dense).view(B, N, H, Dh)

        # score[b,i,j,h] = sum_d Q[b,i,h,d] * E[h,d] * K[b,j,h,d] / sqrt(d_head)
        score1 = torch.einsum('bihd,bjhd->bijh', Q1 * e1_vec, K1) * self.scale  # (B,N,N,H)
        score2 = torch.einsum('bihd,bjhd->bijh', Q2 * e2_vec, K2) * self.scale

        # real pairs = tree edges + self-loops (real nodes only). to_dense_adj gives
        # adj[src, dst]; we need real_pair[i, j] = edge j->i (receiver i attends to
        # sender j), so transpose. Identity when undirected (which SAN requires).
        adj = (to_dense_adj(batch.edge_index, batch.batch, max_num_nodes=N) > 0).transpose(1, 2)  # (B,N,N)
        self_loops = (
            torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
            & node_mask.unsqueeze(2)
        )
        real_pair = adj | self_loops                       # (B,N,N)
        key_valid = node_mask.unsqueeze(1)                 # (B,1,N) - True for real keys
        virtual_pair = (~real_pair) & key_valid & node_mask.unsqueeze(2)

        score = torch.where(real_pair.unsqueeze(-1), score1, score2).clamp(-5.0, 5.0)
        # Out-of-place mask (not in-place *=) so autograd keeps the unmodified exp
        # output; padded keys then contribute zero mass to both softmaxes.
        exp_s = torch.exp(score) * key_valid.unsqueeze(-1)   # (B,N,N,H)

        # Paper Eq. 5: two separate softmaxes (real / virtual) over keys j.
        real_f = real_pair.unsqueeze(-1)
        virt_f = virtual_pair.unsqueeze(-1)
        sum_real = (exp_s * real_f).sum(2, keepdim=True).clamp(min=1e-8)   # (B,N,1,H)
        sum_virt = (exp_s * virt_f).sum(2, keepdim=True).clamp(min=1e-8)
        w = (
            exp_s * real_f / (sum_real * (1.0 + self.gamma))
            + exp_s * virt_f * self.gamma / (sum_virt * (1.0 + self.gamma))
        )

        h_out = torch.einsum('bijh,bjhd->bihd', w, V).reshape(B, N, H * Dh)
        h_out = h_out[node_mask]                            # (N_total, hidden_dim)
        return self.out_proj(self.out_dropout(h_out))


def _build_norm(norm: Literal["batchnorm", "layernorm"], hidden_dim: int) -> nn.Module:
    if norm == "batchnorm":
        return nn.BatchNorm1d(hidden_dim)
    if norm == "layernorm":
        return nn.LayerNorm(hidden_dim)
    raise ValueError(f"Unknown SAN norm: {norm!r}")
