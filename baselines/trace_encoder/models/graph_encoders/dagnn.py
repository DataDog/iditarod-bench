from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import (
    MessagePassing,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.typing import OptTensor
from torch_geometric.utils import degree, softmax

_AGG_TYPES = frozenset(["attn_h", "mattn_h"])
_READOUT_POOLS = {"max": global_max_pool, "mean": global_mean_pool, "add": global_add_pool}
_NODE_NORMS = frozenset(["none", "layer"])


class DAGNNTraceEncoder(nn.Module):
    """DAGNN over the span tree (Thost & Chen, ICLR 2021)"""

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_vn: bool = False,
        pooling: str = "mean",
        bidirectional: bool = True,
        agg: str = "attn_h",
        readout_pool: str = "max",
        readout_include_input: bool = False,
        node_norm: str = "none",
        **kwargs,
    ) -> None:
        super().__init__()
        if use_vn:
            raise ValueError(
                "DAGNNTraceEncoder does not support use_vn=True (it has its own endpoint readout)"
            )
        if pooling != "mean":
            raise ValueError(
                "DAGNNTraceEncoder readout is governed by readout_pool, not the top-level pooling; "
                f"set pooling='mean' (got {pooling!r})."
            )
        if agg not in _AGG_TYPES:
            raise ValueError(f"Unknown agg={agg!r}. Valid: {sorted(_AGG_TYPES)}")
        if readout_pool not in _READOUT_POOLS:
            raise ValueError(f"Unknown readout_pool={readout_pool!r}. Valid: {sorted(_READOUT_POOLS)}")
        if node_norm not in _NODE_NORMS:
            raise ValueError(f"Unknown node_norm={node_norm!r}. Valid: {sorted(_NODE_NORMS)}")

        self._output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.readout_include_input = readout_include_input
        dirs = 1 + int(bidirectional)

        # Node-feature embedding (per-feature Embedding + affine projection, no activation -
        # the GRU/attention carry the non-linearities). h^0 = input_proj(features), dim = hidden_dim.
        self.embed_layers = nn.ModuleList(
            [nn.Embedding(vocab_size, embed_dim) for vocab_size in embed_vocab_sizes.values()]
        )
        input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Forward: parameter-free sum (in-degree <= 1 => parent copy). Reverse: per-layer attention.
        self.fwd_agg = _SumAggregator(flow="source_to_target")
        self.cells_fwd = nn.ModuleList([nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers)])
        if bidirectional:
            attn_cls = _AdditiveAttn if agg == "attn_h" else _MultiplicativeAttn
            self.attn_rev = nn.ModuleList([attn_cls(hidden_dim) for _ in range(num_layers)])
            self.cells_rev = nn.ModuleList([nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers)])

        # Optional per-layer state norm (paper has none; default off). LayerNorm, never BatchNorm
        # (single-node traces + DDP). Applied to each GRU output.
        if node_norm == "layer":
            self.node_norm_fwd = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
            self.node_norm_rev = (
                nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)]) if bidirectional else None
            )
        else:
            self.node_norm_fwd = self.node_norm_rev = None

        # Readout: per direction, concat all layers (+ h^0 if readout_include_input), pool, project.
        self._readout = _READOUT_POOLS[readout_pool]
        per_dir = hidden_dim * num_layers + (hidden_dim if readout_include_input else 0)
        readout_dim = per_dir * dirs
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(readout_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: Batch, ids=None) -> Tensor:
        h0 = self._encode_nodes(batch)  # (N, hidden) = h^0
        ei = batch.edge_index
        n = h0.size(0)
        self._check_inputs(batch, ei, n)

        batch_vec = batch.batch
        if batch_vec is None:
            batch_vec = torch.zeros(n, dtype=torch.long, device=h0.device)
        B = int(batch_vec.max().item()) + 1 if batch_vec.numel() else 1

        depth_fwd, depth_rev = batch.topo_depth_fwd, batch.topo_depth_rev

        # Forward sweep (root->leaf): edges active at level l have their CHILD (target) at depth l.
        states_fwd = self._run_direction(
            h0, ei, depth_fwd, edge_level=depth_fwd[ei[1]],
            cells=self.cells_fwd, norms=self.node_norm_fwd, attn_list=None,
        )
        H_fwd = self._stack_layers(h0, states_fwd)
        g = self._readout(H_fwd[depth_rev == 0], batch_vec[depth_rev == 0], size=B)  # leaves (sinks)

        if self.bidirectional:
            # Reverse sweep (leaf->root): edges active at level l have their PARENT (source) at depth l.
            states_rev = self._run_direction(
                h0, ei, depth_rev, edge_level=depth_rev[ei[0]],
                cells=self.cells_rev, norms=self.node_norm_rev, attn_list=self.attn_rev,
            )
            H_rev = self._stack_layers(h0, states_rev)
            g_rev = self._readout(H_rev[depth_fwd == 0], batch_vec[depth_fwd == 0], size=B)  # root (sources)
            g = torch.cat([g, g_rev], dim=-1)

            # DDP guard: keep attn_rev in the autograd graph on edgeless batches (else find_unused_parameters=False hangs).
            if self.training:
                g = g + (0.0 * sum(p.sum() for p in self.attn_rev.parameters())).to(g.dtype)

        return self.output_proj(self.dropout(g))

    def _run_direction(
        self,
        h0: Tensor,
        ei: Tensor,
        depth: Tensor,
        edge_level: Tensor,
        cells: nn.ModuleList,
        norms: Optional[nn.ModuleList],
        attn_list: Optional[nn.ModuleList],
    ) -> list[Tensor]:
        """One full DAGNN sweep. Depth-outer/layer-inner: at level l, layer i, predecessors contribute
        their already-finalized layer-i state (lower depth => all layers done) and the node's own
        layer-(i-1) state comes from the previous inner iteration. ``attn_list=None`` => forward
        (param-free sum); else reverse (per-layer attention). Returns ``[h^1, ..., h^L]``."""
        n, L = h0.size(0), self.num_layers
        # new_zeros => inherits dtype+device (bf16-correct under autocast); fresh per forward.
        state = [h0.new_zeros(n, self.hidden_dim) for _ in range(L)]
        max_level = int(depth.max().item()) if depth.numel() else 0

        for level in range(max_level + 1):
            nodes = (depth == level).nonzero(as_tuple=True)[0]  # GLOBAL node indices (1-D nonzero)
            if nodes.numel() == 0:
                continue
            sub_ei = ei[:, edge_level == level] if level > 0 else ei[:, :0]
            inp = h0[nodes]  # h^0 for these nodes; threads through layers below as h^{i}
            for i in range(L):
                if sub_ei.size(1) == 0:  # sources (level 0) have no predecessors => zero message
                    msg = None
                elif attn_list is None:  # forward: parameter-free sum over the (single) parent
                    msg = self.fwd_agg(state[i], sub_ei)[nodes]
                else:  # reverse: attention over children; query = own previous-layer state (mattn only)
                    query = h0 if i == 0 else state[i - 1]
                    msg = attn_list[i](state[i], sub_ei, query)[nodes]
                inp = cells[i](inp, msg)  # GRUCell(input=h^{i}, hidden=message) - NOT the reverse (GG-NN)
                if norms is not None:
                    inp = norms[i](inp)
                state[i] = state[i].index_copy(0, nodes, inp)  # out-of-place (in-place breaks autograd)
        return state

    def _stack_layers(self, h0: Tensor, states: list[Tensor]) -> Tensor:
        """Concat per-node states across layers (+ h^0 if readout_include_input) -> (N, per_dir)."""
        parts = ([h0] if self.readout_include_input else []) + states
        return torch.cat(parts, dim=-1)

    def _encode_nodes(self, batch: Batch) -> Tensor:
        """Linear projection of categorical + one-hot + numerical features (no activation)."""
        parts = [emb(batch.x_cat[:, i]) for i, emb in enumerate(self.embed_layers)]
        if parts:
            x = torch.cat(parts + [batch.x_onehot, batch.x_num], dim=-1)
        else:
            x = torch.cat([batch.x_onehot, batch.x_num], dim=-1)
        return self.input_proj(x)

    def _check_inputs(self, batch: Batch, ei: Tensor, n: int) -> None:
        """Defense-in-depth for the tree-specialization invariants (config enforces them too)."""
        if getattr(batch, "topo_depth_fwd", None) is None or getattr(batch, "topo_depth_rev", None) is None:
            raise RuntimeError(
                "DAGNNTraceEncoder requires precomputed topo_depth_fwd/topo_depth_rev on the batch; "
                "set compute_topo_depth=True in the graph encoder config."
            )
        if ei.numel() == 0:
            return
        if int(degree(ei[1], num_nodes=n, dtype=torch.long).max()) > 1:
            raise RuntimeError(
                "DAGNNTraceEncoder requires directed in-degree <= 1 (rooted-tree edges, "
                "make_undirected=False); found a node with multiple parents."
            )
        if bool((ei[0] == ei[1]).any()):
            raise RuntimeError("DAGNNTraceEncoder: self-loops are not supported.")


# =============================================================================
# Predecessor aggregators (PyG MessagePassing). Forward flow source->target (parent into child);
# reverse flow target->source (children into parent). Ported from vthost/DAGNN AttnConv/MultAttnConv.
# =============================================================================


class _SumAggregator(MessagePassing):
    """Parameter-free sum over predecessors. On a tree the forward direction has a single parent, so
    this equals DAGNN's attention (weight 1) with no dead parameters."""

    def __init__(self, flow: str) -> None:
        super().__init__(aggr="add", flow=flow)

    def forward(self, h: Tensor, edge_index: Tensor) -> Tensor:
        return self.propagate(edge_index, h=h)

    def message(self, h_j: Tensor) -> Tensor:
        return h_j


class _AdditiveAttn(MessagePassing):
    """DAGNN additive attention, KEY-ONLY. The query term ``w_q . h_v^{l-1}`` and the bias are
    per-target constants inside the softmax, so they cancel (and would be dead params); we drop them
    and score the predecessor key alone: ``a_u = w . h_u^l``. Reverse flow (children -> parent)."""

    def __init__(self, hidden: int) -> None:
        super().__init__(aggr="add", flow="target_to_source")
        self.attn_lin = nn.Linear(hidden, 1, bias=False)

    def forward(self, h: Tensor, edge_index: Tensor, query: Optional[Tensor] = None) -> Tensor:
        return self.propagate(edge_index, h=h)  # query unused (cancels)

    def message(self, h_j: Tensor, index: Tensor, ptr: OptTensor, size_i: Optional[int]) -> Tensor:
        a = softmax(self.attn_lin(h_j), index, ptr, size_i)  # softmax over predecessors per target
        return h_j * a


class _MultiplicativeAttn(MessagePassing):
    """DAGNN multiplicative (bilinear) attention: ``a_u = <W_q h_v^{l-1}, W_k h_u^l>``. The query
    (the aggregating node's previous-layer state) modulates child weighting - it does NOT cancel.
    Reverse flow (children -> parent); ``q_i`` is the query lifted to the aggregating (parent) node."""

    def __init__(self, hidden: int) -> None:
        super().__init__(aggr="add", flow="target_to_source")
        self.lin_q = nn.Linear(hidden, hidden)
        self.lin_k = nn.Linear(hidden, hidden)

    def forward(self, h: Tensor, edge_index: Tensor, query: Tensor) -> Tensor:
        return self.propagate(edge_index, h=h, q=query)

    def message(
        self, h_j: Tensor, q_i: Tensor, index: Tensor, ptr: OptTensor, size_i: Optional[int]
    ) -> Tensor:
        a = (self.lin_q(q_i) * self.lin_k(h_j)).sum(dim=-1, keepdim=True)
        a = softmax(a, index, ptr, size_i)
        return h_j * a
