"""Trace-encoder graph transforms (PyG ``BaseTransform``, composed via ``Compose``).

The SPD / Laplacian compute and the ``SPATIAL_POS_*`` sentinels live here rather than in
``graph.py``: ``graph.py`` imports this module for the build ``Compose``, so putting them there
would create a ``graph`` <-> ``transforms`` import cycle.
"""
from __future__ import annotations

import logging

import igraph
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import degree, dense_to_sparse, get_laplacian, to_undirected

logger = logging.getLogger(__name__)

# Sentinels for ``spatial_pos`` / its dense-batched form.
#
# ``SPATIAL_POS_UNREACHABLE`` is written by ``_compute_spatial_pos`` for pairs with no path on
# the undirected adjacency. ``SPATIAL_POS_PADDING`` is written by ``_dense_spatial_pos`` (in
# ``graph.py``) for off-graph cells when it pads per-graph ``(N_i, N_i)`` blocks into a dense
# ``(B, Nmax, Nmax)``. Both describe the same field's semantics; the encoder maps them to
# different embedding bins (unreachable -> learnable scalar, padding -> frozen padding_idx row).
SPATIAL_POS_UNREACHABLE = -1
SPATIAL_POS_PADDING = -2


# -- read-time augmentation (TRAIN dataset only) ----------------------------------------------


class SignFlip(BaseTransform):
    """Random per-graph eigenvector sign-flip for the Laplacian PE (eigenvectors have a ``v`` /
    ``-v`` sign ambiguity, so flipping makes the encoder invariant to it). Applied at read-time on
    the train dataset, NOT in the model forward. Flips ``lap_eig`` ONLY (never ``lap_eigvals``);
    clones so the decoded ``Data`` is never mutated.
    """

    def forward(self, data: Data) -> Data:
        lap_eig = getattr(data, "lap_eig", None)
        if lap_eig is None:
            return data
        data = data.clone()
        # Draw the +/-1 flips as int then cast - torch.randint rejects float dtypes on some
        # torch builds/backends (e.g. "randint_cpu not implemented for Float").
        sign = (torch.randint(0, 2, (lap_eig.size(1),)) * 2 - 1).to(lap_eig.dtype)
        data.lap_eig = lap_eig * sign
        return data


# -- build-time structural attributes (PyG transforms; gated into the build Compose) ----------


class Centrality(BaseTransform):
    """In/out-degree (Graphormer centrality encoding). Reads the DIRECTED edges -> must run BEFORE
    any ToUndirected. ``degree(edge_index[i])`` == the per-edge count in ``_build_graph``."""

    def forward(self, data: Data) -> Data:
        n = data.num_nodes
        ei = data.edge_index
        data.in_degree = degree(ei[1], n, dtype=torch.long)
        data.out_degree = degree(ei[0], n, dtype=torch.long)
        return data


class SpatialPos(BaseTransform):
    """Graphormer all-pairs SPD (undirected), flattened row-major. Builds the undirected adjacency
    internally -> order-independent vs ToUndirected."""

    def forward(self, data: Data) -> Data:
        ei = data.edge_index
        data.spatial_pos = _compute_spatial_pos(ei[0].tolist(), ei[1].tolist(), data.num_nodes)
        return data


class LapEigPE(BaseTransform):
    """Top-k Laplacian eigenpairs: eigenvectors (``lap_eig``) + eigenvalues (``lap_eigvals``) +
    ``lap_eig_n_valid``. Custom because PyG's ``AddLaplacianEigenvectorPE`` drops the eigenvalues,
    doesn't pad to k for short graphs, and bakes a compute-time sign-flip (the per-epoch flip is
    done in ``SignFlip``)."""

    def __init__(self, k: int) -> None:
        self.k = k

    def forward(self, data: Data) -> Data:
        ei = data.edge_index
        vecs, vals, n_valid = _compute_lap_eigpairs(
            ei[0].tolist(), ei[1].tolist(), data.num_nodes, self.k
        )
        data.lap_eig, data.lap_eigvals, data.lap_eig_n_valid = vecs, vals, n_valid
        return data


class Undirected(BaseTransform):
    """Symmetrize ``edge_index`` ONLY (the model's message-passing edges). Unlike PyG's
    ``ToUndirected`` it does NOT propagate to node/graph attributes, so structural attrs already on
    the Data are untouched (PyG's would mangle e.g. ``lap_eig_n_valid`` of shape (1,) when E==1)."""

    def forward(self, data: Data) -> Data:
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        return data


class TopoDepth(BaseTransform):
    """Per-node longest-path topological depth in both directions (``topo_depth_fwd`` root->leaf,
    ``topo_depth_rev`` leaf->root), for DAGNN's order-respecting sweep. Reads DIRECTED edges -> must
    run before Undirected. NOT named ``*index*`` so PyG batches them by plain concatenation (it would
    otherwise offset ``*index*`` attributes as node indices)."""

    def forward(self, data: Data) -> Data:
        ei = data.edge_index
        data.topo_depth_fwd = _top_sort_depth(ei, data.num_nodes)             # root -> leaf
        data.topo_depth_rev = _top_sort_depth(ei.flip(0), data.num_nodes)     # leaf -> root (edges reversed)
        return data


# -- PACE build-time structure: PaceVirtualSink -> PaceCanonical -> PaceReach (DIRECTED edges) ----------


class PaceVirtualSink(BaseTransform):
    """Append PACE's virtual super-sink ``v*`` (edge ``leaf -> v*`` from every out-degree-0 node) so the
    augmented DAG has one sink reachable from all - the readout node. Runs FIRST; injected post-normalisation."""

    def __init__(self, virtual_cat: list[int], onehot_total_dim: int, n_numerical: int) -> None:
        self.virtual_cat = torch.tensor(virtual_cat, dtype=torch.long).view(1, -1)  # (1, n_embed_feats)
        self.onehot_total_dim = onehot_total_dim
        self.n_numerical = n_numerical

    def forward(self, data: Data) -> Data:
        n = data.num_nodes
        ei = data.edge_index
        out_deg = degree(ei[0], n, dtype=torch.long) if ei.numel() else torch.zeros(n, dtype=torch.long)
        leaves = (out_deg == 0).nonzero(as_tuple=True)[0]            # out-degree-0 nodes -> point to v*
        vstar = n                                                   # new node, appended last
        data.x_cat = torch.cat([data.x_cat, self.virtual_cat], dim=0)
        data.x_onehot = torch.cat(
            [data.x_onehot, data.x_onehot.new_zeros(1, self.onehot_total_dim)], dim=0
        )
        data.x_num = torch.cat([data.x_num, data.x_num.new_zeros(1, self.n_numerical)], dim=0)
        sink_edges = torch.stack([leaves, torch.full((leaves.numel(),), vstar, dtype=torch.long)])
        data.edge_index = torch.cat([ei, sink_edges], dim=1)
        data.num_nodes = n + 1
        return data


class PaceCanonical(BaseTransform):
    """Canonical node index for the dag2seq PE: igraph ``canonical_permutation`` on the DIRECTED graph,
    colored by discrete features. Stores ``pace_canon_idx`` (N,) long. Runs after PaceVirtualSink."""

    def forward(self, data: Data) -> Data:
        n = data.num_nodes
        edges = data.edge_index.t().tolist()
        g = igraph.Graph(n=n, edges=edges, directed=True)
        perm = g.canonical_permutation(color=_node_colors(data))
        data.pace_canon_idx = torch.tensor(perm, dtype=torch.long)
        return data


class PaceReach(BaseTransform):
    """Ancestor reachability for PACE's attention mask, flat row-major (N*N,) int8 (``v*``'s row is
    all-ones). Flat like ``spatial_pos``; ``collate`` densifies it to ``(B, Nmax, Nmax)``."""

    def forward(self, data: Data) -> Data:
        data.pace_reach = _pace_reachability(data.edge_index, data.num_nodes)
        return data


# -- DAGformer build-time structure: DAGRA reachability + DAGPE depth (DIRECTED edges) ----------


class DagStruct(BaseTransform):
    """DAGformer build-time structure (Luo, Thost & Shi, NeurIPS 2023): the bidirectional reachability edge
    set ``dag_rr_edge_index`` (transitive closure + self-loops; DAGRA) and per-node depth ``dag_depth`` (DAGPE)."""

    def forward(self, data: Data) -> Data:
        n = data.num_nodes
        reach = _pace_reachability(data.edge_index, n).view(n, n).bool()  # reach[q,k]: k ancestor of q, or k==q
        comp = reach | reach.t()                                          # comparable u self (diagonal kept)
        data.dag_rr_edge_index = dense_to_sparse(comp)[0]                 # (2, |R|) long; self-loops included
        data.dag_depth = _top_sort_depth(data.edge_index, n)             # (N,) long, longest-path, root=0
        return data


# -- SPD / Laplacian compute ------------------------------------------------------------------


def _compute_spatial_pos(src: list[int], dst: list[int], n: int) -> torch.Tensor:
    """Per-graph all-pairs SPD on the undirected adjacency, flattened row-major.

    Returns (N*N,) int16 with:
        0                          on the diagonal cells
        1..diameter                positive finite distances
        SPATIAL_POS_UNREACHABLE    for pairs with no path

    Flat storage (rather than (N, N)) is required by PyG's SQLite cache, which reshapes loaded
    tensors via ``view(*size)`` and rejects ``view(-1, -1)``. Stored un-clamped: the encoder bins
    these at forward time, so changing the model's ``max_spatial_distance`` does not require cache
    invalidation.
    """
    if n == 1:
        return torch.zeros(1, dtype=torch.int16)
    if not src:
        # Edge-less graph: every off-diagonal pair is unreachable, diagonal is self.
        arr = np.full((n, n), SPATIAL_POS_UNREACHABLE, dtype=np.int16)
        np.fill_diagonal(arr, 0)
        return torch.from_numpy(arr.reshape(-1))

    # Undirected sparse adjacency (rows = src+dst, cols = dst+src for symmetry).
    rows = np.asarray(src + dst, dtype=np.int32)
    cols = np.asarray(dst + src, dtype=np.int32)
    data = np.ones(rows.size, dtype=np.float32)
    adj = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    dist = shortest_path(adj, method="D", unweighted=True)  # (N, N) float64
    # Map unreachable (inf) to the sentinel BEFORE int16 cast - direct cast of inf produces
    # -2147483648 -> wraps to garbage in int16.
    finite = np.isfinite(dist)
    out = np.where(finite, dist, SPATIAL_POS_UNREACHABLE).astype(np.int16)
    return torch.from_numpy(out.reshape(-1))


def _compute_lap_eigpairs(
    src: list[int], dst: list[int], n: int, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-K non-trivial eigenpairs of the symmetric normalised Laplacian.

    Returns ``(eigvecs, eigvals, n_valid)`` where:
      eigvecs:    (N, k) float32 - eigenvectors, zero-padded columns for graphs with fewer than
                  k non-trivial eigenvectors.
      eigvals:    (N, k) float32 - matching eigenvalues broadcast to all N nodes (same k values
                  repeated per row); zero for padding columns.
      n_valid:    (1,)   long    - number of non-padding columns; batches to (B,) under PyG. Used
                  by SAN for the LPE padding mask.
    """
    zero_vecs = torch.zeros((n, k), dtype=torch.float32)
    zero_vals = torch.zeros((n, k), dtype=torch.float32)
    zero_valid = torch.zeros(1, dtype=torch.long)

    if n <= 1 or not src:
        return zero_vecs, zero_vals, zero_valid

    # Build the symmetric normalised Laplacian via PyG.
    edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)
    edge_index_L, edge_weight_L = get_laplacian(edge_index, normalization="sym", num_nodes=n)
    rows = edge_index_L[0].numpy()
    cols = edge_index_L[1].numpy()
    L_sym = sp.coo_matrix((edge_weight_L.numpy(), (rows, cols)), shape=(n, n)).tocsr()

    # Dense eigh for small graphs (returns all n eigenvalues); sparse eigsh otherwise.
    # Threshold 100 matches PyG's ``AddLaplacianEigenvectorPE``.
    try:
        if n <= 100:
            eigvals, eigvecs = np.linalg.eigh(L_sym.toarray())
        else:
            # k+1 smallest, to drop the trivial one.
            eigvals, eigvecs = eigsh(L_sym, k=min(k + 1, n - 1), which="SM", tol=1e-6)
    except Exception as exc:  # noqa: BLE001 - eigendecomposition can fail on pathological graphs
        logger.warning("Lap PE eigendecomposition failed on n=%d graph: %s - using zero PE",
                       n, exc)
        return zero_vecs, zero_vals, zero_valid

    # ``eigh`` returns sorted; ``eigsh`` with which='SM' does NOT - without an explicit argsort
    # the trivial 0-eigenvector can land at index != 0 and corrupt the PE.
    idx = eigvals.argsort()
    eigvecs = eigvecs[:, idx]
    eigvals = eigvals[idx]

    # Drop the trivial eigenvector (smallest eigenvalue, ~0) and keep up to k.
    avail_vecs = eigvecs[:, 1 : k + 1].astype(np.float32)  # (n, <=k)
    avail_vals = eigvals[1 : k + 1].astype(np.float32)     # (<=k,)
    n_valid = avail_vecs.shape[1]

    out_vecs = np.zeros((n, k), dtype=np.float32)
    out_vals = np.zeros((n, k), dtype=np.float32)
    out_vecs[:, :n_valid] = avail_vecs
    out_vals[:, :n_valid] = np.broadcast_to(avail_vals, (n, n_valid))

    return (
        torch.from_numpy(out_vecs),
        torch.from_numpy(out_vals),
        torch.tensor([n_valid], dtype=torch.long),
    )


def _top_sort_depth(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    """Longest-path topological depth per node (sources = 0), as a ``(N,)`` long tensor.

    A node's depth is the iteration at which all its predecessors are already assigned, i.e.
    ``1 + max(predecessor depth)`` (0 for sources). Ported from the DAGNN reference
    (vthost/DAGNN, ``src/utils_dag.py:top_sort``) with cycle detection. Longest-path leveling (not an
    arbitrary topological order) guarantees every edge crosses strictly between levels, so all nodes
    at one level can be processed in parallel.
    """
    if n == 0:
        return torch.zeros(0, dtype=torch.long)
    node_ids = np.arange(n)
    depth = np.zeros(n, dtype=np.int64)
    unevaluated = np.ones(n, dtype=bool)
    parents = edge_index[0].cpu().numpy()
    children = edge_index[1].cpu().numpy()

    step = 0
    while unevaluated.any():
        # A child is "not ready" while any of its parents is still unevaluated.
        unready_children = children[unevaluated[parents]]
        ready = unevaluated & ~np.isin(node_ids, unready_children)
        if not ready.any():
            raise ValueError(
                "TopoDepth: graph has a cycle or invalid parent pointers "
                "(no topological progress with nodes remaining)"
            )
        depth[ready] = step
        unevaluated[ready] = False
        step += 1

    return torch.from_numpy(depth)


def _node_colors(data: Data) -> list[int]:
    """Stable per-node color for canonical labeling: a deterministic id per distinct DISCRETE-feature
    tuple, assigned by SORTED order (NOT salted ``hash()``, so it is stable across processes/runs)."""
    cat = data.x_cat.tolist()
    onehot = data.x_onehot.to(torch.int64).tolist()  # one-hot entries are 0/1
    keys = [tuple(c) + tuple(o) for c, o in zip(cat, onehot)]
    order = {k: i for i, k in enumerate(sorted(set(keys)))}
    return [order[k] for k in keys]


def _pace_reachability(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    """Ancestor reachability for PACE's mask, flat row-major (N*N,) int8: ``reach[q,k]=1`` iff ``k``
    reaches ``q`` (ancestor) or ``k==q``. Topological propagation (no O(N^3) matrix power)."""
    reach = np.zeros((n, n), dtype=np.int8)
    np.fill_diagonal(reach, 1)  # k == q (self); every row keeps >=1 unmasked entry
    if edge_index.numel():
        src = edge_index[0].cpu().numpy().tolist()
        dst = edge_index[1].cpu().numpy().tolist()
        depth = _top_sort_depth(edge_index, n).cpu().numpy()
        parents: list[list[int]] = [[] for _ in range(n)]
        for s, d in zip(src, dst):
            parents[d].append(s)
        for q in np.argsort(depth, kind="stable"):  # parents (strictly shallower) processed first
            for p in parents[q]:
                reach[q] |= reach[p]
    return torch.from_numpy(reach.reshape(-1))
