"""GraphTraceDataset: the graph trace-encoder data handler.

Builds per-trace PyG ``Data`` from span DataFrames and caches them in a local ``SQLiteDatabase``
(flat ``cache_dir/graphs.db``). The structural compute (SPD / Laplacian) and the ``SPATIAL_POS_*``
sentinels live in ``transforms.py``.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator

import datasets as hf_datasets
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data, SQLiteDatabase
from torch_geometric.transforms import Compose
from tqdm import tqdm

from baselines.trace_encoder.data.dataset import (
    TraceBatch,
    TraceDataset,
    TraceSample,
)
from baselines.trace_encoder.data.transforms import (
    SPATIAL_POS_PADDING,
    Centrality,
    DagStruct,
    LapEigPE,
    PaceCanonical,
    PaceReach,
    PaceVirtualSink,
    SignFlip,
    SpatialPos,
    TopoDepth,
    Undirected,
)

logger = logging.getLogger(__name__)

_VALID_NORMS = frozenset(["none", "log1p", "zscore", "minmax", "graph_zscore", "graph_minmax"])

_PERSIST_CHUNK = 10_000  # graphs materialised in RAM per insert (keeps the build streaming)

# The only per-trace attrs collate densifies into (B, Nmax, Nmax) - the quadratic cost. Each is
# read by exactly one encoder (spatial_pos -> Graphormer, pace_reach -> PACE; see each encoder's
# `uses_dense_struct`). The `dense_keep` arg to collate drops the ones the target encoder does not
# consume, so e.g. a GIN batch never builds/moves a spatial_pos it never reads.
_DENSE_STRUCT_KEYS = frozenset({"spatial_pos", "pace_reach"})


# =============================================================================
# Storage helpers
# =============================================================================


def storage_schema(full_schema: dict) -> dict:
    """Schema actually written to / read from SQLiteDatabase.

    Drops zero-width tensor columns (size like ``(-1, 0)``) - PyG deserializes via
    ``tensor.view(*size)`` which raises on ``view(-1, 0)``. The dropped columns are
    rematerialized at read time from ``num_nodes`` (see :func:`fill_zero_width`).
    """
    out: dict = {}
    for k, v in full_schema.items():
        if isinstance(v, dict) and "size" in v and any(d == 0 for d in v["size"]):
            continue
        out[k] = v
    return out


def fill_zero_width(row: dict, full_schema: dict) -> dict:
    """Add zero-width tensors back to a row read from the storage schema."""
    n = row["num_nodes"]
    for k, v in full_schema.items():
        if k in row or not isinstance(v, dict) or "size" not in v:
            continue
        h, w = v["size"]
        h = n if h == -1 else h
        row[k] = torch.zeros((h, w), dtype=v["dtype"])
    return row


# =============================================================================
# GraphTraceDataset
# =============================================================================


class GraphTraceDataset(TraceDataset):
    """Graph traces: span DataFrame -> per-trace PyG ``Data``, cached in a PyG SQLite DB.

    Owns vocabulary fitting (embed + onehot categoricals) and dataset-wise numerical
    normalisation stats (zscore / minmax - fit on training traces only). Per-graph
    normalisations (graph_zscore / graph_minmax) and ``log1p`` need no fit. The embedding
    lookup (nn.Embedding) lives in the model; this only maps string values to integer indices.

    The built ``Data`` carries ``x_cat`` / ``x_onehot`` / ``x_num`` (node features), ``edge_index``,
    ``in_degree`` / ``out_degree``, ``spatial_pos`` (undirected SPD, flat row-major int16, with
    ``SPATIAL_POS_UNREACHABLE`` for no-path pairs; flat so it concatenates under PyG batching, then
    ``collate`` pads it dense ``(B, Nmax, Nmax)``), and ``num_nodes``. With ``lap_eig_k > 0`` it also
    carries the top-k Laplacian eigenpairs ``lap_eig`` / ``lap_eigvals`` (+ ``lap_eig_n_valid``;
    eigenvalues used by SAN). See ``db_schema`` for exact dtypes/shapes.
    """

    encoder_type = "graph"
    state_filename = "graph_vocab.json"
    store_filename = "graphs.db"
    store_name = "graphs"
    manifest_filename = "graph_manifest.json"
    parallel_build_ok = True  # supports sharded parallel build + merge_shards (see persist/merge_shards)

    def __init__(
        self,
        embed_features: list[str],
        embed_dim: int,
        onehot_features: list[str],
        numerical_features: list[str],
        numerical_normalization: str | list[str],
        make_undirected: bool,
        lap_eig_k: int = 0,
        compute_topo_depth: bool = False,
        compute_pace_struct: bool = False,
        compute_dag_struct: bool = False,
    ) -> None:
        super().__init__()
        self._embed_vocabs: dict[str, dict[str, int]] = {}
        self._onehot_vocabs: dict[str, list[str]] = {}
        self._num_stats: dict[str, dict[str, float]] = {}
        self._init_config(
            embed_features, embed_dim, onehot_features, numerical_features,
            numerical_normalization, make_undirected, lap_eig_k, compute_topo_depth,
            compute_pace_struct, compute_dag_struct,
        )
        self._fitted = False
        # Read-side state (per-thread SQLite handle; opened lazily in _ensure_graph_db).
        # Activation-checkpoint recomputation can read the dataset from a different thread
        # during backward, and sqlite3 connections cannot cross thread boundaries.
        self._graph_db_local = threading.local()
        self._graph_db_path: str | None = None

    def _init_config(
        self,
        embed_features: list[str],
        embed_dim: int,
        onehot_features: list[str],
        numerical_features: list[str],
        numerical_normalization: str | list[str],
        make_undirected: bool,
        lap_eig_k: int,
        compute_topo_depth: bool = False,
        compute_pace_struct: bool = False,
        compute_dag_struct: bool = False,
    ) -> None:
        if lap_eig_k < 0:
            raise ValueError(f"lap_eig_k must be >= 0 (0 disables LapEig), got {lap_eig_k}")
        self._embed_features = list(embed_features)
        self._embed_dim = embed_dim
        self._onehot_features = list(onehot_features)
        self._numerical_features = list(numerical_features)
        self._make_undirected = make_undirected
        self._lap_eig_k = lap_eig_k
        self._compute_topo_depth = compute_topo_depth
        self._compute_pace_struct = compute_pace_struct
        self._compute_dag_struct = compute_dag_struct

        if isinstance(numerical_normalization, str):
            self._num_norms: list[str] = [numerical_normalization] * len(numerical_features)
        else:
            self._num_norms = list(numerical_normalization)
        if len(self._num_norms) != len(self._numerical_features):
            raise ValueError(
                f"numerical_normalization has {len(self._num_norms)} entries "
                f"but numerical_features has {len(self._numerical_features)}"
            )
        invalid = [n for n in self._num_norms if n not in _VALID_NORMS]
        if invalid:
            raise ValueError(f"Unknown normalization(s) {invalid}. Valid: {sorted(_VALID_NORMS)}")

        self._signflip = SignFlip() if lap_eig_k > 0 else None
        self._pipeline = self._make_pipeline()

    def _make_pipeline(self) -> Compose:
        # PACE's own pipeline (virtual super-sink -> canonical index -> reachability); no Centrality/SPD/Laplacian.
        if self._compute_pace_struct:
            return Compose([
                PaceVirtualSink(self._virtual_cat(), self.onehot_total_dim, len(self._numerical_features)),
                PaceCanonical(),
                PaceReach(),
            ])
        # DAGformer pipeline: DAGRA reachability edges + DAGPE depth (directed edges, no centrality/SPD).
        if self._compute_dag_struct:
            return Compose([DagStruct()])
        # Build-time structural attributes on the DIRECTED edges (Centrality / SpatialPos /
        # LapEigPE) then Undirected last (the model's message-passing edges), gated by config.
        steps: list = [Centrality(), SpatialPos()]
        if self._lap_eig_k > 0:
            steps.append(LapEigPE(self._lap_eig_k))
        if self._compute_topo_depth:
            steps.append(TopoDepth())
        if self._make_undirected:
            steps.append(Undirected())
        return Compose(steps)

    def _virtual_cat(self) -> list[int]:
        """v*'s per-embed-feature index: the reserved ``<VIRTUAL>`` id (filled by fit(); 0 pre-fit)."""
        return [self._embed_vocabs.get(feat, {}).get("<VIRTUAL>", 0) for feat in self._embed_features]

    @classmethod
    def from_config(cls, cfg: Any) -> "GraphTraceDataset":
        return cls(
            embed_features=cfg.embed_features,
            embed_dim=cfg.embed_dim,
            onehot_features=cfg.onehot_features,
            numerical_features=cfg.numerical_features,
            numerical_normalization=cfg.numerical_normalization,
            make_undirected=cfg.make_undirected,
            lap_eig_k=cfg.lap_eig_k,
            compute_topo_depth=cfg.compute_topo_depth,
            compute_pace_struct=cfg.compute_pace_struct,
            compute_dag_struct=cfg.compute_dag_struct,
        )

    @classmethod
    def load(cls, path: Path) -> "GraphTraceDataset":
        """A fitted dataset from a saved ``graph_vocab.json`` - model side (configure_model)."""
        data = json.loads(Path(path).read_text())
        ds = cls(**cls._config_from_json(data))
        ds._apply_vocab(data)
        return ds

    # -- build-time ----------------------------------------------------------
    def fit(self, spans: pd.DataFrame, train_ids: set[str]) -> None:
        """Build vocabularies and dataset-wise numerical stats from training traces only
        (in-memory convenience wrapper over the streaming :meth:`fit_streaming` path)."""
        self.fit_streaming([spans[spans["trace_id"].isin(train_ids)]])

    def fit_columns(self) -> list[str]:
        """Only the columns the fit reads: trace ids + the categorical features (+ any numerical
        feature that carries a dataset-level stat). Drives parquet projection on the fit pass."""
        stat_feats = [f for f, norm in zip(self._numerical_features, self._num_norms)
                      if norm in ("zscore", "minmax")]
        cols = ["trace_id", *self._embed_features, *self._onehot_features, *stat_feats]
        return list(dict.fromkeys(cols))

    def fit_streaming(self, span_frames: Iterable[pd.DataFrame]) -> None:
        """Build vocabs and dataset-wise numerical stats by accumulating over an iterator of TRAIN
        span frames (one instance at a time), so peak RAM never holds the whole train split."""
        embed_uniques: dict[str, set[str]] = {f: set() for f in self._embed_features}
        onehot_uniques: dict[str, set[str]] = {f: set() for f in self._onehot_features}
        stat_norms = {f: norm for f, norm in zip(self._numerical_features, self._num_norms)
                      if norm in ("zscore", "minmax")}
        # zscore -> running (n, sum, sumsq); minmax -> running (min, max).
        acc = {f: {"n": 0, "sum": 0.0, "sumsq": 0.0, "min": np.inf, "max": -np.inf} for f in stat_norms}
        n_traces = 0
        n_spans = 0

        for spans in span_frames:
            n_spans += len(spans)
            n_traces += spans["trace_id"].nunique()
            for feat in self._embed_features:
                if feat in spans.columns:
                    embed_uniques[feat].update(spans[feat].dropna().astype(str).unique().tolist())
            for feat in self._onehot_features:
                if feat in spans.columns:
                    onehot_uniques[feat].update(spans[feat].dropna().astype(str).unique().tolist())
            for feat in stat_norms:
                if feat not in spans.columns:
                    continue
                vals = spans[feat].to_numpy(dtype=float)
                vals = vals[~np.isnan(vals)]
                if len(vals) == 0:
                    continue
                a = acc[feat]
                a["n"] += int(len(vals))
                a["sum"] += float(vals.sum())
                a["sumsq"] += float((vals ** 2).sum())
                a["min"] = min(a["min"], float(vals.min()))
                a["max"] = max(a["max"], float(vals.max()))

        for feat in self._embed_features:
            values = sorted(embed_uniques[feat])
            self._embed_vocabs[feat] = {"<UNK>": 0, **{v: i + 1 for i, v in enumerate(values)}}
            if self._compute_pace_struct:
                # Reserve a dedicated <VIRTUAL> id (last index) so v* gets its own learned embedding.
                self._embed_vocabs[feat]["<VIRTUAL>"] = len(self._embed_vocabs[feat])

        for feat in self._onehot_features:
            self._onehot_vocabs[feat] = sorted(onehot_uniques[feat])

        for feat, norm in stat_norms.items():
            a = acc[feat]
            if a["n"] == 0:
                logger.warning("GraphTraceDataset: feature %r has no valid training values, skipping stats", feat)
                continue
            if norm == "zscore":
                mean = a["sum"] / a["n"]
                var = max(a["sumsq"] / a["n"] - mean * mean, 0.0)
                self._num_stats[feat] = {"mean": float(mean), "std": max(float(var ** 0.5), 1e-8)}
            else:  # minmax
                self._num_stats[feat] = {"min": a["min"], "range": max(a["max"] - a["min"], 1e-8)}

        self._fitted = True
        # Rebuild the pipeline now vocabs exist (PACE's PaceVirtualSink needs <VIRTUAL> ids + one-hot width).
        self._pipeline = self._make_pipeline()
        logger.info("GraphTraceDataset fit: %d train traces, %d spans", n_traces, n_spans)

    def build(self, spans: pd.DataFrame, progress: bool = True) -> Iterator[tuple[str, Data]]:
        """Convert all traces to ``(trace_id, Data)``: base graph (node features + DIRECTED
        edges) then the structural-attribute ``Compose``. Streamable; ``progress`` toggles the
        per-call build log + tqdm (off for the per-instance streaming build)."""
        if not self._fitted:
            raise RuntimeError("GraphTraceDataset not fitted - call fit() first")
        groups = spans.groupby("trace_id")
        if progress:
            n_traces = spans["trace_id"].nunique()
            logger.info("GraphTraceDataset: building %d graphs...", n_traces)
            groups = tqdm(groups, total=n_traces, desc="Graph build")
        for trace_id, group in groups:
            yield str(trace_id), self._pipeline(self._build_graph(group))

    def persist(self, samples: Iterator[tuple[str, Data]], cache_dir: Path) -> None:
        """Stream the built graphs into ``graphs.db`` chunk by chunk so peak RAM stays bounded
        (~one ``_PERSIST_CHUNK`` of ``Data``), never materialising the whole build at once."""
        store_keys = set(storage_schema(self.db_schema()).keys())
        db_path = cache_dir / self.store_filename
        if db_path.exists():
            db_path.unlink()  # a prior partial build would fail multi_insert on UNIQUE
        db = SQLiteDatabase(
            path=str(db_path), name=self.store_name, schema=storage_schema(self.db_schema())
        )
        trace_ids: list[str] = []
        offset = 0
        while chunk := list(islice(samples, _PERSIST_CHUNK)):
            db.multi_insert(
                indices=range(offset, offset + len(chunk)),
                data_list=[{k: v for k, v in td.to_dict().items() if k in store_keys} for _, td in chunk],
            )
            trace_ids.extend(tid for tid, _ in chunk)
            offset += len(chunk)
        db.close()
        # The id-list Arrow is the id-map source for attach() (graph stores data in graphs.db,
        # so "traces" carries only the trace_id order - matching the SQLite row indices).
        hf_datasets.Dataset.from_dict({"trace_id": trace_ids}).save_to_disk(str(cache_dir / "traces"))

    def merge_shards(self, shard_dirs: list[str], cache_dir: Path) -> None:
        """Concatenate per-worker shards (each a self-contained ``persist`` output: ``graphs.db`` +
        ``traces`` Arrow) into the final ``graphs.db`` + ``traces`` Arrow. Rows are re-inserted at a
        global offset in shard order, and the Arrow trace_id order matches that insertion order so
        ``attach``'s ``trace_id -> row index`` map stays consistent (row order differs from a
        sequential build but is purely internal). Raises on a count mismatch or duplicate trace_id.

        API re-insert (reads each shard's stored rows and re-inserts) - correctness first; a raw-SQL
        ``ATTACH``+``INSERT…SELECT`` byte-copy is a possible later optimization (the merge is one-time
        and off the critical path).

        Each shard dir is deleted as soon as it is merged, so peak disk stays ~1x the dataset (data
        moves shards -> final) instead of 2x (all shards + a full final copy coexisting) - the 2x is
        what filled the ephemeral node disk."""
        schema = storage_schema(self.db_schema())
        out_path = cache_dir / self.store_filename
        if out_path.exists():
            out_path.unlink()
        out_db = SQLiteDatabase(path=str(out_path), name=self.store_name, schema=schema)
        all_ids: list[str] = []
        seen: set[str] = set()
        offset = 0
        for sd in shard_dirs:
            sd = Path(sd)
            shard_db = SQLiteDatabase(
                path=str(sd / self.store_filename), name=self.store_name, schema=schema
            )
            ids = list(hf_datasets.load_from_disk(str(sd / "traces"))["trace_id"])
            n = len(shard_db)
            if n != len(ids):
                shard_db.close(); out_db.close()
                raise RuntimeError(f"shard {sd}: {n} graphs vs {len(ids)} trace_ids")
            for lo in range(0, n, _PERSIST_CHUNK):
                hi = min(lo + _PERSIST_CHUNK, n)
                rows = shard_db.multi_get(range(lo, hi))
                out_db.multi_insert(indices=range(offset + lo, offset + hi), data_list=rows)
            shard_db.close()
            for t in ids:
                if t in seen:
                    out_db.close()
                    raise RuntimeError(f"duplicate trace_id across shards: {t!r}")
                seen.add(t)
            all_ids.extend(ids)
            offset += n
            shutil.rmtree(sd, ignore_errors=True)  # free this shard before merging the next (~1x peak disk)
        out_db.close()
        hf_datasets.Dataset.from_dict({"trace_id": all_ids}).save_to_disk(str(cache_dir / "traces"))
        logger.info("merge_shards: %d shards -> %d graphs in %s", len(shard_dirs), offset, out_path)

    def write_manifest(self, cache_dir: Path) -> None:
        (cache_dir / self.manifest_filename).write_text(json.dumps({
            "encoder_type": self.encoder_type,
            "cache_fingerprint": self.cache_fingerprint(),
            "schema_fields": sorted(self.db_schema().keys()),
        }))

    def save_state(self, cache_dir: Path) -> None:
        data = {
            "embed_features": self._embed_features,
            "embed_dim": self._embed_dim,
            "onehot_features": self._onehot_features,
            "numerical_features": self._numerical_features,
            "numerical_normalization": self._num_norms,
            "make_undirected": self._make_undirected,
            "lap_eig_k": self._lap_eig_k,
            "compute_topo_depth": self._compute_topo_depth,
            "compute_pace_struct": self._compute_pace_struct,
            "compute_dag_struct": self._compute_dag_struct,
            "embed_vocabs": self._embed_vocabs,
            "onehot_vocabs": self._onehot_vocabs,
            "num_stats": self._num_stats,
        }
        (cache_dir / self.state_filename).write_text(json.dumps(data, indent=2))
        logger.info("GraphTraceDataset state saved -> %s", cache_dir / self.state_filename)

    def cache_fingerprint(self) -> str:
        # Value-affecting fit-config -> the cache-dir key. embed/onehot are sorted; num/num_norm
        # keep config order - preserve that asymmetry exactly (it IS the cache key).
        if self._compute_pace_struct:
            suffix = ":pace_struct"
        elif self._compute_dag_struct:
            suffix = ":dag_struct"
        else:
            suffix = ":with_centrality_spd"
            if self._lap_eig_k > 0:
                suffix += f"_lapeig_k{self._lap_eig_k}"
            if self._compute_topo_depth:
                suffix += "_topo"
        return (
            f":backend=sqlite"
            f":embed={sorted(self._embed_features)}"
            f":embed_dim={self._embed_dim}"
            f":onehot={sorted(self._onehot_features)}"
            f":num={self._numerical_features}"
            f":num_norm={self._num_norms}"
            f":undirected={self._make_undirected}"
            f"{suffix}"
        )

    def cache_is_valid(self, cache_dir: Path) -> bool:
        # Detects a graph cache built with a DIFFERENT db_schema than the current code (bug #3):
        # the cache-dir key encodes the fit-config but not the schema shape.
        manifest_path = cache_dir / self.manifest_filename
        if not manifest_path.exists():
            return True  # legacy cache (pre-manifest) - trust the cache-dir key
        m = json.loads(manifest_path.read_text())
        return (m.get("cache_fingerprint") == self.cache_fingerprint()
                and m.get("schema_fields") == sorted(self.db_schema().keys()))

    # -- read-time (per-thread SQLite handle; Dataset never shares a connection) --
    def load_state(self, path: Path) -> None:
        data = json.loads(Path(path).read_text())
        self._init_config(**self._config_from_json(data))
        self._apply_vocab(data)

    def attach(self, cache_dir: Path) -> None:
        super().attach(cache_dir)  # load_state(graph_vocab.json) + "traces" Arrow id-map
        self._graph_db_path = str(cache_dir / self.store_filename)

    def model_input_spec(self) -> dict[str, Any]:
        return {
            "embed_vocab_sizes": self.embed_vocab_sizes,
            "embed_dim": self._embed_dim,
            "onehot_total_dim": self.onehot_total_dim,
            "n_numerical": self.n_numerical,
        }

    def decode(self, raw_row: Any) -> Data:
        return Data(**fill_zero_width(raw_row, self.db_schema()))

    def _get_row(self, idx: int) -> Any:
        return self._ensure_graph_db()[idx]

    def _apply_augment(self, sample: Data) -> Data:
        return self._signflip(sample) if self._signflip is not None else sample

    def empty(self) -> Data:
        # A single-node zero dummy carrying EXACTLY the fields build() produces for this config -
        # incl. lap_eigvals / lap_eig_n_valid when lap_eig_k > 0.
        schema = self.db_schema()
        if self._compute_pace_struct:
            # 2-node augmented dummy (real node 0 -> v*), matching build() on a single-span trace.
            x_cat = torch.zeros((2, len(self._embed_features)), dtype=torch.long)
            if self._embed_features:
                x_cat[1] = torch.tensor(self._virtual_cat(), dtype=torch.long)
            return Data(
                x_cat=x_cat,
                x_onehot=torch.zeros((2, self.onehot_total_dim), dtype=torch.float32),
                x_num=torch.zeros((2, len(self._numerical_features)), dtype=torch.float32),
                edge_index=torch.tensor([[0], [1]], dtype=torch.long),
                pace_canon_idx=torch.tensor([0, 1], dtype=torch.long),
                pace_reach=torch.tensor([1, 0, 1, 1], dtype=torch.int8),
                num_nodes=2,
            )
        if self._compute_dag_struct:
            # Single-node dummy with a self-loop reachability edge (DAGRA self-loop) and depth 0.
            return Data(
                x_cat=torch.zeros((1, len(self._embed_features)), dtype=torch.long),
                x_onehot=torch.zeros((1, self.onehot_total_dim), dtype=torch.float32),
                x_num=torch.zeros((1, len(self._numerical_features)), dtype=torch.float32),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                dag_rr_edge_index=torch.tensor([[0], [0]], dtype=torch.long),
                dag_depth=torch.zeros(1, dtype=torch.long),
                num_nodes=1,
            )
        lap = "lap_eig" in schema
        topo = "topo_depth_fwd" in schema
        return Data(
            x_cat=torch.zeros((1, schema["x_cat"]["size"][1]), dtype=schema["x_cat"]["dtype"]),
            x_onehot=torch.zeros((1, schema["x_onehot"]["size"][1]), dtype=schema["x_onehot"]["dtype"]),
            x_num=torch.zeros((1, schema["x_num"]["size"][1]), dtype=schema["x_num"]["dtype"]),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            in_degree=torch.zeros(1, dtype=torch.long),
            out_degree=torch.zeros(1, dtype=torch.long),
            spatial_pos=torch.zeros(1, dtype=torch.int16),
            lap_eig=torch.zeros((1, schema["lap_eig"]["size"][1]), dtype=torch.float32) if lap else None,
            lap_eigvals=torch.zeros((1, schema["lap_eigvals"]["size"][1]), dtype=torch.float32) if lap else None,
            lap_eig_n_valid=torch.zeros(1, dtype=torch.long) if lap else None,
            topo_depth_fwd=torch.zeros(1, dtype=torch.long) if topo else None,
            topo_depth_rev=torch.zeros(1, dtype=torch.long) if topo else None,
            num_nodes=1,
        )

    def collate(
        self, samples: list[TraceSample | None], dense_keep: frozenset[str] | None = None
    ) -> TraceBatch:
        """Collate per-trace ``Data`` into a PyG ``Batch``, densifying ``spatial_pos`` / ``pace_reach``
        into ``(B, Nmax, Nmax)``.

        ``dense_keep`` (the target encoder's :attr:`uses_dense_struct`): when given, the dense struct
        attrs NOT in it are dropped BEFORE batching, so they are never concatenated (``O(ΣNi²)``),
        never densified (``O(B·Nmax²)``), and never moved to device. ``None`` (default) keeps every
        dense attr present - the legacy path used by TR's collators and any non-FD caller.
        """
        resolved = [s if s is not None else self.empty() for s in samples]
        if dense_keep is not None:
            drop = _DENSE_STRUCT_KEYS - frozenset(dense_keep)
            if drop:
                # Rebuild filtered Data rather than mutating in place: collate must not have a
                # destructive side effect on its (freshly-decoded) inputs, and the dropped dense
                # tensor is never copied. Kept tensors are shared by reference (Batch copies them).
                resolved = [
                    Data(**{k: v for k, v in d.to_dict().items() if k not in drop}) for d in resolved
                ]
        batch = Batch.from_data_list(resolved)
        if hasattr(batch, "spatial_pos") and batch.spatial_pos is not None:
            batch.spatial_pos = _dense_spatial_pos(batch)
        if hasattr(batch, "pace_reach") and batch.pace_reach is not None:
            batch.pace_reach = _dense_reach(batch)
        return batch

    def __getstate__(self) -> dict:
        # Drop the thread-local SQLite connections: neither is picklable. Workers re-open lazily
        # on first access via _ensure_graph_db() (DDP / num_workers > 0).
        state = self.__dict__.copy()
        state.pop("_graph_db_local", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._graph_db_local = threading.local()

    def _ensure_graph_db(self) -> SQLiteDatabase:
        # Open per-thread and per-process: handles spawn (new local after unpickle), fork
        # (inherited connection from a different pid), and activation-checkpoint recomputation
        # (backward can run in a different thread from forward).
        pid = os.getpid()
        db = getattr(self._graph_db_local, "db", None)
        if db is None or getattr(self._graph_db_local, "pid", None) != pid:
            db = SQLiteDatabase(
                path=self._graph_db_path,
                name=self.store_name,
                schema=storage_schema(self.db_schema()),
            )
            # Read-only on workers: cheap insurance against any write path. mmap-backed pages
            # give the lazy-load behaviour.
            db.cursor.execute("PRAGMA query_only = 1")
            db.cursor.execute("PRAGMA mmap_size = 268435456")  # 256 MB
            self._graph_db_local.db = db
            self._graph_db_local.pid = pid
        return db

    # -- fitted-state properties (available after fit / load) ------------------
    @property
    def embed_vocab_sizes(self) -> dict[str, int]:
        """Vocab size per embed feature (includes <UNK> at index 0)."""
        return {feat: len(vocab) for feat, vocab in self._embed_vocabs.items()}

    @property
    def onehot_total_dim(self) -> int:
        """Total concatenated one-hot dimension across all onehot_features."""
        return sum(len(vals) + 1 for vals in self._onehot_vocabs.values())

    @property
    def n_numerical(self) -> int:
        return len(self._numerical_features)

    @property
    def fitted(self) -> bool:
        return self._fitted

    def db_schema(self) -> dict:
        """Schema for storing per-trace ``Data`` rows in a `torch_geometric.data.SQLiteDatabase`.

        Node-feature widths are pinned (after fit), node count is free (`-1`), ``edge_index`` is
        variable on its second axis, ``num_nodes`` is a scalar int.
        """
        if not self._fitted:
            raise RuntimeError("GraphTraceDataset.db_schema requires fit() / load() first")
        if self._compute_pace_struct:
            # PACE-only fields: canonical index (one-hot PE) + flat ancestor reachability (mask).
            return {
                "x_cat":          {"dtype": torch.long,    "size": (-1, len(self._embed_features))},
                "x_onehot":       {"dtype": torch.float32, "size": (-1, self.onehot_total_dim)},
                "x_num":          {"dtype": torch.float32, "size": (-1, len(self._numerical_features))},
                "edge_index":     {"dtype": torch.long,    "size": (2, -1)},
                "pace_canon_idx": {"dtype": torch.long,    "size": (-1,)},
                "pace_reach":     {"dtype": torch.int8,    "size": (-1,)},
                "num_nodes":      int,
            }
        if self._compute_dag_struct:
            # DAGformer fields: reachability edge set (DAGRA, stored like edge_index) + per-node depth (DAGPE).
            return {
                "x_cat":             {"dtype": torch.long,    "size": (-1, len(self._embed_features))},
                "x_onehot":          {"dtype": torch.float32, "size": (-1, self.onehot_total_dim)},
                "x_num":             {"dtype": torch.float32, "size": (-1, len(self._numerical_features))},
                "edge_index":        {"dtype": torch.long,    "size": (2, -1)},
                "dag_rr_edge_index": {"dtype": torch.long,    "size": (2, -1)},
                "dag_depth":         {"dtype": torch.long,    "size": (-1,)},
                "num_nodes":         int,
            }
        schema = {
            "x_cat":       {"dtype": torch.long,    "size": (-1, len(self._embed_features))},
            "x_onehot":    {"dtype": torch.float32, "size": (-1, self.onehot_total_dim)},
            "x_num":       {"dtype": torch.float32, "size": (-1, len(self._numerical_features))},
            "edge_index":  {"dtype": torch.long,    "size": (2, -1)},
            "in_degree":   {"dtype": torch.long,    "size": (-1,)},
            "out_degree":  {"dtype": torch.long,    "size": (-1,)},
            "spatial_pos": {"dtype": torch.int16,   "size": (-1,)},
            "num_nodes":   int,
        }
        # LapEig fields are opt-in: only present when lap_eig_k > 0. lap_eigvals / lap_eig_n_valid
        # are only consumed by SAN; caches built before their introduction simply lack them.
        if self._lap_eig_k > 0:
            schema["lap_eig"] = {"dtype": torch.float32, "size": (-1, self._lap_eig_k)}
            schema["lap_eigvals"] = {"dtype": torch.float32, "size": (-1, self._lap_eig_k)}
            schema["lap_eig_n_valid"] = {"dtype": torch.long, "size": (1,)}
        # Topo depths are opt-in (DAGNN): two 1-D per-node longs, only when compute_topo_depth.
        if self._compute_topo_depth:
            schema["topo_depth_fwd"] = {"dtype": torch.long, "size": (-1,)}
            schema["topo_depth_rev"] = {"dtype": torch.long, "size": (-1,)}
        return schema

    # -- internal graph construction -------------------------------------------
    def _build_graph(self, spans: pd.DataFrame) -> Data:
        """Base graph: node features + DIRECTED edges only. Structural attributes (in/out-degree,
        spatial_pos, LapEig) and make_undirected are added by the ``Compose`` pipeline (they read
        the directed edges)."""
        spans = spans.reset_index(drop=True)
        n = len(spans)

        span_to_idx: dict[str, int] = {str(sid): i for i, sid in enumerate(spans["span_id"])}

        src, dst = [], []
        for i, row in spans.iterrows():
            pid = str(row.get("parent_id", "") or "")
            if pid and pid != "0" and pid in span_to_idx:
                src.append(span_to_idx[pid])
                dst.append(i)

        edge_index = (
            torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
        )
        return Data(
            x_cat=self._build_cat_embed(spans),
            x_onehot=self._build_onehot(spans),
            x_num=self._build_numerical(spans),
            edge_index=edge_index,
            num_nodes=n,
        )

    def _build_cat_embed(self, spans: pd.DataFrame) -> torch.Tensor:
        if not self._embed_features:
            return torch.zeros((len(spans), 0), dtype=torch.long)
        columns = []
        for feat in self._embed_features:
            vocab = self._embed_vocabs.get(feat, {"<UNK>": 0})
            if feat in spans.columns:
                indices = [
                    vocab.get(str(v) if pd.notna(v) else "<UNK>", 0)
                    for v in spans[feat]
                ]
            else:
                indices = [0] * len(spans)
            columns.append(indices)
        return torch.tensor(list(zip(*columns)), dtype=torch.long)

    def _build_onehot(self, spans: pd.DataFrame) -> torch.Tensor:
        if not self._onehot_features:
            return torch.zeros((len(spans), 0), dtype=torch.float32)
        parts: list[torch.Tensor] = []
        for feat in self._onehot_features:
            vocab_vals = self._onehot_vocabs.get(feat, [])
            dim = len(vocab_vals) + 1  # index 0 = UNK
            val_to_idx = {v: i + 1 for i, v in enumerate(vocab_vals)}
            if feat in spans.columns:
                indices = [
                    val_to_idx.get(str(v) if pd.notna(v) else "<UNK>", 0)
                    for v in spans[feat]
                ]
            else:
                indices = [0] * len(spans)
            oh = torch.zeros(len(spans), dim)
            for j, idx in enumerate(indices):
                oh[j, idx] = 1.0
            parts.append(oh)
        return torch.cat(parts, dim=-1).float()

    def _build_numerical(self, spans: pd.DataFrame) -> torch.Tensor:
        if not self._numerical_features:
            return torch.zeros((len(spans), 0), dtype=torch.float32)
        parts: list[np.ndarray] = []
        for feat, norm in zip(self._numerical_features, self._num_norms):
            if feat in spans.columns:
                vals = spans[feat].fillna(0.0).values.astype(np.float64)
            else:
                vals = np.zeros(len(spans), dtype=np.float64)

            if norm == "log1p":
                vals = np.log1p(np.maximum(vals, 0.0))
            elif norm == "zscore":
                s = self._num_stats.get(feat, {"mean": 0.0, "std": 1.0})
                vals = (vals - s["mean"]) / s["std"]
            elif norm == "minmax":
                s = self._num_stats.get(feat, {"min": 0.0, "range": 1.0})
                vals = (vals - s["min"]) / s["range"]
            elif norm == "graph_minmax":
                v_min, v_max = vals.min(), vals.max()
                vals = (vals - v_min) / max(v_max - v_min, 1e-8)
            elif norm == "graph_zscore":
                vals = (vals - vals.mean()) / max(vals.std(), 1e-8)
            # norm == "none": no change

            parts.append(vals.astype(np.float32))

        return torch.tensor(np.stack(parts, axis=1), dtype=torch.float32)

    # -- save/load helpers ------------------------------------------------------
    @staticmethod
    def _config_from_json(data: dict) -> dict:
        return {
            "embed_features": data["embed_features"],
            "embed_dim": data["embed_dim"],
            "onehot_features": data["onehot_features"],
            "numerical_features": data["numerical_features"],
            "numerical_normalization": data["numerical_normalization"],
            "make_undirected": data["make_undirected"],
            "lap_eig_k": data.get("lap_eig_k", 0),
            "compute_topo_depth": data.get("compute_topo_depth", False),
            "compute_pace_struct": data.get("compute_pace_struct", False),
            "compute_dag_struct": data.get("compute_dag_struct", False),
        }

    def _apply_vocab(self, data: dict) -> None:
        self._embed_vocabs = data["embed_vocabs"]
        self._onehot_vocabs = data["onehot_vocabs"]
        self._num_stats = data["num_stats"]
        self._fitted = True
        # Rebuild the pipeline now the real vocabs are loaded (mirrors fit()): without this, a
        # load_state()-then-build() path (e.g. parallel build workers) would keep the empty-vocab
        # pipeline from _init_config, baking wrong <VIRTUAL> ids / one-hot width into PACE's
        # PaceVirtualSink. Harmless for non-PACE pipelines; load-bearing for compute_pace_struct.
        self._pipeline = self._make_pipeline()


def _dense_spatial_pos(batch: Batch) -> torch.Tensor:
    """Slice the flat ``batch.spatial_pos`` per graph and pad into ``(B, Nmax, Nmax)``.

    The flat tensor is the concatenation of per-graph row-major ``(N_i, N_i)`` SPD blocks; the
    split uses the cumulative sum of ``N_i^2`` and pads with ``SPATIAL_POS_PADDING`` so the encoder
    can distinguish padding from genuinely unreachable real-real pairs.
    """
    ptr = batch.ptr  # (B+1,)
    flat = batch.spatial_pos
    n_per_graph = (ptr[1:] - ptr[:-1]).tolist()
    Nmax = max(n_per_graph) if n_per_graph else 0
    B = len(n_per_graph)
    dense = torch.full(
        (B, Nmax, Nmax), SPATIAL_POS_PADDING, dtype=flat.dtype, device=flat.device,
    )
    offset = 0
    for i, n_i in enumerate(n_per_graph):
        end = offset + n_i * n_i
        dense[i, :n_i, :n_i] = flat[offset:end].view(n_i, n_i)
        offset = end
    return dense


def _dense_reach(batch: Batch) -> torch.Tensor:
    """Slice flat ``batch.pace_reach`` per graph and pad into ``(B, Nmax, Nmax)`` bool (pad cells
    ``False``). Mirrors :func:`_dense_spatial_pos`; the encoder ORs in the identity for NaN-safety."""
    ptr = batch.ptr  # (B+1,)
    flat = batch.pace_reach
    n_per_graph = (ptr[1:] - ptr[:-1]).tolist()
    Nmax = max(n_per_graph) if n_per_graph else 0
    B = len(n_per_graph)
    dense = torch.zeros((B, Nmax, Nmax), dtype=torch.bool, device=flat.device)
    offset = 0
    for i, n_i in enumerate(n_per_graph):
        end = offset + n_i * n_i
        dense[i, :n_i, :n_i] = flat[offset:end].view(n_i, n_i).bool()
        offset = end
    return dense
