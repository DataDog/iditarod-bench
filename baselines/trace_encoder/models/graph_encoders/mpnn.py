"""MPNN trace encoders: GIN, GCN, GATv2.

All three subclass ``_BaseMPNNTraceEncoder`` and share its forward path (categorical
+ one-hot + numerical → hidden_dim, then L convs, then a configurable readout).

Virtual node (true-node convention, Gilmer et al., 2017 "master node"):
    - When ``use_vn=True``, one VN per graph is appended to the batch in forward.
    - VN is initialised from sum-pool of the graph's real-node features.
    - VN is connected bidirectionally to every real node of its graph.
    - The MPNN treats the VN like any other node — same conv, same update rule.
    - For ``pooling="vn"``: the graph embedding is the VN's row in the final node tensor.
    - For ``pooling="sum"|"mean"|"attention"|"jk_sum"|"gated"``: VN is excluded from readout.

The VN is added at forward time (not at build / batch time) so cached graphs stay
clean and ``use_vn`` is purely a model decision (no cache invalidation when toggled).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import (
    GATv2Conv,
    GCNConv,
    GINConv,
    global_add_pool,
    global_mean_pool,
)
from torch_geometric.nn.aggr import AttentionalAggregation


class _BaseMPNNTraceEncoder(nn.Module):
    """Shared init and forward path for all message-passing trace encoders.

    Graphormer is **not** a subclass: its dense-attention forward path has nothing
    in common with the conv loop, and it lives in ``graphormer.py`` as a sibling.
    """

    def __init__(
        self,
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
    ) -> None:
        super().__init__()
        self._output_dim = output_dim
        self._use_vn = use_vn
        self._pooling = pooling
        self._dropout = dropout

        if pooling == "vn" and not use_vn:
            raise ValueError("pooling='vn' requires use_vn=True")

        self.embed_layers = nn.ModuleList([
            nn.Embedding(vocab_size, embed_dim)
            for vocab_size in embed_vocab_sizes.values()
        ])

        input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Subclasses populate self.convs
        self.convs: nn.ModuleList

        if pooling == "attention":
            self.attention_pool = AttentionalAggregation(gate_nn=nn.Linear(hidden_dim, 1))
        elif pooling == "gated":
            self.gated_pool = _GatedReadout(hidden_dim)

        # jk_sum concatenates h^(0) ... h^(K), so the projection input grows with depth.
        proj_in_dim = hidden_dim * (num_layers + 1) if pooling == "jk_sum" else hidden_dim
        self.output_proj = nn.Linear(proj_in_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, batch: Batch, ids=None) -> torch.Tensor:
        x = self._encode_nodes(batch)
        edge_index, batch_vec = batch.edge_index, batch.batch

        if self._use_vn:
            x, edge_index, batch_vec, vn_indices = self._add_virtual_node(
                x, edge_index, batch_vec, n_graphs=batch.num_graphs,
            )
        else:
            vn_indices = None

        # jk_sum: keep per-layer node tensors h^(0), h^(1), ..., h^(K).
        xs = [x] if self._pooling == "jk_sum" else None

        # ReLU after every layer except the last — keeps the readout-input unbounded
        # (OGB convention). GINConv's internal MLP ends in Linear, so this is the
        # only inter-layer non-linearity for both GIN and GATv2.
        last = len(self.convs) - 1
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < last:
                x = F.relu(x)
            x = F.dropout(x, p=self._dropout, training=self.training)
            if xs is not None:
                xs.append(x)

        if self._pooling == "jk_sum":
            return self._jk_readout(xs, batch_vec, vn_indices)
        return self._readout(x, batch_vec, vn_indices)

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

    def _add_virtual_node(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch_vec: torch.Tensor,
        n_graphs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append one VN per graph, connect bidirectionally to all real nodes.

        Layout after appending (real-then-VN):
            x:         (n_real + B, hidden)
            batch_vec: (n_real + B,)        — real-node block followed by [0, 1, ..., B-1]
            vn_indices: tensor [n_real, n_real+1, ..., n_real+B-1]

        ``n_graphs`` is taken from ``Batch.num_graphs`` (already a Python int) to
        avoid a CPU-GPU sync via ``.item()``.
        """
        n_real = x.size(0)
        device = x.device

        # VN init: sum-pool of each graph's real-node features
        vn_x = global_add_pool(x, batch_vec)                                # (B, hidden)
        x = torch.cat([x, vn_x], dim=0)                                     # (n_real + B, hidden)

        vn_batch = torch.arange(n_graphs, device=device)
        new_batch_vec = torch.cat([batch_vec, vn_batch])                    # (n_real + B,)

        # VN edges: for each real node n in graph g, add (n, n_real+g) and (n_real+g, n)
        real_idx = torch.arange(n_real, device=device)
        vn_idx_for_real = n_real + batch_vec                                # (n_real,)
        edges_to_vn = torch.stack([real_idx, vn_idx_for_real], dim=0)
        edges_from_vn = torch.stack([vn_idx_for_real, real_idx], dim=0)
        new_edge_index = torch.cat([edge_index, edges_to_vn, edges_from_vn], dim=1)

        vn_indices = torch.arange(n_real, n_real + n_graphs, device=device)
        return x, new_edge_index, new_batch_vec, vn_indices

    def _jk_readout(
        self,
        xs: list[torch.Tensor],
        batch_vec: torch.Tensor,
        vn_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        """Jumping-Knowledge sum-concat readout (GIN paper, Xu et al., 2019).

        h_G = CONCAT( SUM({h_v^(k) : v ∈ V}) | k = 0, 1, ..., K )

        VN nodes (if present) are excluded from the per-layer sum-pool — VN
        influences message passing but is not part of the graph-level aggregate.
        """
        if vn_indices is not None:
            n_real = xs[0].size(0) - vn_indices.size(0)
            batch_vec = batch_vec[:n_real]
            xs = [x[:n_real] for x in xs]
        pooled = [global_add_pool(x, batch_vec) for x in xs]
        g = torch.cat(pooled, dim=-1)
        return self.output_proj(g)

    def _readout(
        self,
        x: torch.Tensor,
        batch_vec: torch.Tensor,
        vn_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        if self._pooling == "vn":
            g = x[vn_indices]
        else:
            # Exclude VN nodes (always at the tail of x when use_vn=True)
            if vn_indices is not None:
                n_real = x.size(0) - vn_indices.size(0)
                x = x[:n_real]
                batch_vec = batch_vec[:n_real]

            if self._pooling == "sum":
                g = global_add_pool(x, batch_vec)
            elif self._pooling == "mean":
                g = global_mean_pool(x, batch_vec)
            elif self._pooling == "attention":
                g = self.attention_pool(x, batch_vec)
            elif self._pooling == "gated":
                g = self.gated_pool(x, batch_vec)
            else:
                raise ValueError(f"Unknown pooling: {self._pooling!r}")

        return self.output_proj(g)


class _GatedReadout(nn.Module):
    """GGNN-style gated graph-level readout (Li et al., 2016, Sec. 7.1).

    h_G = Σ_v sigmoid(gate(h_v)) ⊙ transform(h_v)

    Per-dimension sigmoid gate (NOT softmax across nodes) — the gate decides,
    independently per dimension and per node, what fraction of each feature
    enters the graph-level vector. The output magnitude scales with the number
    of "relevant" nodes, unlike softmax-attention pooling which conserves mass.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_dim, hidden_dim)
        self.transform = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, batch_vec: torch.Tensor) -> torch.Tensor:
        gated = torch.sigmoid(self.gate(x)) * self.transform(x)
        return global_add_pool(gated, batch_vec)


# =============================================================================
# Concrete MPNN encoders
# =============================================================================


class GINTraceEncoder(_BaseMPNNTraceEncoder):
    """GIN (Xu et al., 2019) trace encoder with optional virtual node.

    Each GIN layer: MLP(sum_aggregation(x_neighbours) + x_self).
    Vanilla — no residuals, no layer norm — as discussed.
    """

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
        use_vn: bool = True,
        pooling: str = "vn",
        **kwargs,
    ) -> None:
        super().__init__(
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
        )
        # GIN paper uses BatchNorm1d we use LayerNorm because traces can be single-span (1 node) -> BN raises.
        self.convs = nn.ModuleList([
            GINConv(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
            for _ in range(num_layers)
        ])


class GCNTraceEncoder(_BaseMPNNTraceEncoder):
    """GCN (Kipf & Welling, 2017) trace encoder with optional virtual node."""

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
        use_vn: bool = False,
        pooling: str = "mean",
        **kwargs,
    ) -> None:
        super().__init__(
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
        )
        self.convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
            for _ in range(num_layers)
        ])


class GATv2TraceEncoder(_BaseMPNNTraceEncoder):
    """GATv2 (Brody et al., 2022) trace encoder with optional virtual node.

    ``concat=False`` (default): heads are averaged → each layer outputs hidden_dim.
    ``concat=True``: heads are concatenated → out_per_head = hidden_dim // heads so
    the concatenated output is still hidden_dim.
    """

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
        use_vn: bool = True,
        pooling: str = "vn",
        heads: int = 4,
        concat: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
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
        )
        if concat and hidden_dim % heads != 0:
            raise ValueError(
                f"GATv2TraceEncoder: hidden_dim={hidden_dim} must be divisible by heads={heads} "
                "when concat=True"
            )
        out_per_head = hidden_dim // heads if concat else hidden_dim
        self.convs = nn.ModuleList([
            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=out_per_head,
                heads=heads,
                concat=concat,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
