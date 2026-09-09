from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import degree, to_undirected

from baselines.trace_encoder.models.graph_encoders.dagformer.layers import TransformerEncoderLayer


class DAGformerTraceEncoder(nn.Module):
    """DAGformer (Luo, Thost & Shi, NeurIPS 2023), DAG+SAT variant, trace encoder.

    Wraps the vendored DAGformer core (``layers.py``): each block derives Q/K from a per-node
    ``k_hop``-layer GIN structure extractor (SAT's k-subtree) and V from raw features, then runs DAGRA
    attention -- message passing restricted to the bidirectional reachability set ``dag_rr_edge_index``
    (ancestors u descendants u self) -- followed by a mean-pool readout. DAGPE adds a fixed depth
    sinusoid to the input embedding (``use_dagpe``). Trace adaptation: GIN extractor (no edge features)
    over symmetrized edges (``undirected_extractor``); SAT's degree scaler is available but OFF by
    default (faithful to the published DAG+SAT). ``batch_norm`` controls the block post-norm; the
    extractor BatchNorm is always on (vendored ``StructureExtractor`` default).
    """

    def __init__(
        self,
        embed_vocab_sizes: dict[str, int],
        embed_dim: int,
        onehot_total_dim: int,
        n_numerical: int,
        hidden_dim: int = 128,
        output_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        use_vn: bool = False,
        pooling: str = "mean",
        num_heads: int = 8,
        k_hop: int = 3,
        gnn_type: str = "gin",
        ff_mult: int = 2,
        batch_norm: bool = True,
        undirected_extractor: bool = True,
        degree_scaler: bool = False,
        use_dagpe: bool = True,
        max_depth: int = 1024,
        **kwargs,
    ) -> None:
        super().__init__()
        if use_vn:
            raise ValueError("DAGformerTraceEncoder does not support use_vn=True.")
        if pooling != "mean":
            raise ValueError(
                f"DAGformerTraceEncoder uses a mean-pool readout; set pooling='mean' (got {pooling!r})."
            )
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"DAGformerTraceEncoder: hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}."
            )

        self._output_dim = output_dim
        self._undirected_extractor = undirected_extractor
        self._degree_scaler = degree_scaler
        self._use_dagpe = use_dagpe
        self.max_depth = max_depth

        # Node-feature embedding -> d_model (pure affine, no activation; transformer convention, as SAT/PACE).
        self.embed_layers = nn.ModuleList(
            [nn.Embedding(vocab_size, embed_dim) for vocab_size in embed_vocab_sizes.values()]
        )
        raw_input_dim = len(embed_vocab_sizes) * embed_dim + onehot_total_dim + n_numerical
        self.input_proj = nn.Linear(raw_input_dim, hidden_dim)
        self.input_dropout = nn.Dropout(dropout)

        # DAGPE: fixed (non-learned) Vaswani depth sinusoid, added at input (Luo et al., models.py).
        if use_dagpe:
            self.register_buffer("poe", self._depth_sinusoid(max_depth, hidden_dim), persistent=False)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=ff_mult * hidden_dim,
                dropout=dropout,
                batch_norm=batch_norm,
                pre_norm=False,
                gnn_type=gnn_type,
                num_layers=k_hop,   # -> StructureExtractor GIN depth (the paper's k-subtree)
            )
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, batch: Batch, ids=None) -> Tensor:
        self._check_inputs(batch)
        h = self._encode_nodes(batch)                          # (N, d_model)
        if self._use_dagpe:
            h = h + self.poe[batch.dag_depth]                  # depth sinusoid (DAGPE)
        h = self.input_dropout(h)

        edge_index = batch.edge_index
        if self._undirected_extractor:
            edge_index = to_undirected(edge_index, num_nodes=batch.num_nodes)
        deg = self._degree_scale(edge_index, batch.num_nodes) if self._degree_scaler else None

        for layer in self.layers:
            h = layer(
                h,
                True,                          # SAT: Q/K from the structure extractor
                edge_index,                    # extractor (k-subtree GIN) edges
                None,                          # mask_dag_ (dense path; unused, we use the MP path)
                batch.dag_rr_edge_index,       # DAGRA: reachability message-passing edges
                degree=deg,
                ptr=batch.ptr,
            )
        g = global_mean_pool(h, batch.batch)                   # (B, d_model)
        return self.output_proj(g)

    def _encode_nodes(self, batch: Batch) -> Tensor:
        parts = [emb(batch.x_cat[:, i]) for i, emb in enumerate(self.embed_layers)]
        if parts:
            x = torch.cat(parts + [batch.x_onehot, batch.x_num], dim=-1)
        else:
            x = torch.cat([batch.x_onehot, batch.x_num], dim=-1)
        return self.input_proj(x)

    def _check_inputs(self, batch: Batch) -> None:
        if getattr(batch, "dag_rr_edge_index", None) is None or getattr(batch, "dag_depth", None) is None:
            raise RuntimeError(
                "DAGformerTraceEncoder requires precomputed dag_rr_edge_index / dag_depth on the batch; "
                "set compute_dag_struct=True in the graph encoder config."
            )
        if self._use_dagpe and batch.num_nodes and int(batch.dag_depth.max()) >= self.max_depth:
            raise ValueError(
                f"DAGformerTraceEncoder: node depth {int(batch.dag_depth.max())} >= max_depth={self.max_depth} "
                "(DAGPE sinusoid table size); raise max_depth."
            )

    @staticmethod
    def _degree_scale(edge_index: Tensor, num_nodes: int) -> Tensor:
        deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float)
        return 1.0 / torch.sqrt(1.0 + deg)

    @staticmethod
    def _depth_sinusoid(max_depth: int, dim: int) -> Tensor:
        position = torch.arange(max_depth).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        poe = torch.zeros(max_depth, dim)
        poe[:, 0::2] = torch.sin(position * div_term)
        poe[:, 1::2] = torch.cos(position * div_term[: poe[:, 1::2].size(1)])  # trim handles odd dim
        return poe
