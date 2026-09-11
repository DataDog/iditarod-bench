"""Trace-encoder data layer: the per-type build/read contract.

A ``TraceDataset`` owns everything data-side for ONE trace-encoder type (graph / set / vector /
language). One concrete subclass per type; ``factory.build_trace_dataset(cfg)`` dispatches to it.

It is a ``torch.utils.data.Dataset`` used as a composed feature-store: task datasets hold the
task structure and pull trace features by id rather than iterating it, so all trace-read-side
state (id-map, the graph SQLite handle, ``decode``, the per-access transform) stays here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Iterable, Iterator

import datasets as hf_datasets
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch_geometric.data import Batch, Data

logger = logging.getLogger(__name__)

# A built per-trace representation, narrowed by each concrete dataset:
#   graph/set -> Data, vector -> np.ndarray, language -> token dict (flat) or list of them (chunked).
TraceSample = Data | np.ndarray | dict | list[dict]
# A collated batch ready for the encoder forward, by type:
#   graph/set -> PyG Batch, vector -> Tensor (B, dim), language -> token dict of tensors.
TraceBatch = Batch | torch.Tensor | dict[str, torch.Tensor]


class TraceDataset(torch.utils.data.Dataset, ABC):
    """Per-type owner of ``trace id -> features`` and their build / persist / read / collate.

    Concrete subclasses: ``GraphTraceDataset``, ``SetTraceDataset``,
    ``VectorTraceDataset``, ``LanguageTraceDataset``. Each declares its ``encoder_type`` (and ``state_filename`` for
    the fitted-state file it writes/reads).

    The common skeleton here is the read path: ``attach`` loads the ``traces`` Arrow id-map,
    ``get_by_id`` maps ``trace_id -> row index -> decode -> (optional) augment``. Per-type
    subclasses supply ``_get_row`` (SQLite vs Arrow) and ``decode``.
    """

    encoder_type: ClassVar[str]
    state_filename: ClassVar[str | None] = None  # fitted-state file in the cache dir, or None
    # Whether this type supports the sharded parallel build (persist a shard per worker, then
    # merge_shards). Default False -> the datamodule uses the sequential build for this type.
    parallel_build_ok: ClassVar[bool] = False
    # Whether this type supports the map-reduce parallel FIT (fit_partial per worker, then fit_merge).
    # Default False -> the datamodule uses the sequential fit_streaming for this type.
    parallel_fit_ok: ClassVar[bool] = False

    @property
    def state_is_split_dependent(self) -> bool:
        """Whether the persisted store depends on WHICH instances are train, hence on the split seed.

        True for anything fitting a vocabulary on the train split. False lets the datamodule key the
        store without the seed and share one build across seeds. Defaults to True, because wrongly
        sharing a store is a silent-wrong-data bug rather than a crash.
        """
        return True

    def __init__(self) -> None:
        self._trace_ds: hf_datasets.Dataset | None = None  # the "traces" Arrow (id-map source)
        self._id_to_idx: dict[str, int] = {}
    
    def get_by_id(self, trace_id: str, augment: bool = False) -> TraceSample:
        """``trace_id`` -> decoded sample. ``augment`` applies the train-only per-access transform
        (graph SignFlip); it is a no-op for types without one."""
        try:
            idx = self._id_to_idx[trace_id]
        except KeyError:
            raise KeyError(
                f"trace_id {trace_id!r} not found in {self.encoder_type} cache - "
                "cache/data mismatch, try force_rebuild_cache=True"
            ) from None
        sample = self.decode(self._get_row(idx))
        return self._apply_augment(sample) if augment else sample

    def get_many(self, trace_ids: list[str], augment: bool = False) -> list[TraceSample]:
        """Bulk counterpart of ``get_by_id``. Override to gather in one shot instead of per row."""
        return [self.get_by_id(t, augment=augment) for t in trace_ids]

    def _rows_to_indices(self, trace_ids: list[str]) -> list[int]:
        """Map ids to row indices, raising the same cache/data-mismatch error ``get_by_id`` raises."""
        try:
            return [self._id_to_idx[t] for t in trace_ids]
        except KeyError as exc:
            raise KeyError(
                f"trace_id {exc.args[0]!r} not found in {self.encoder_type} cache - "
                "cache/data mismatch, try force_rebuild_cache=True"
            ) from None

    @classmethod
    @abstractmethod
    def from_config(cls, cfg: Any) -> "TraceDataset":
        """Build a dataset from a ``TraceEncoderConfig`` (each type reads the fields it needs)."""

    # -- build-time (rank-0, stateful) ------------------------------------------
    @abstractmethod
    def fit(self, spans: pd.DataFrame, train_ids: set[str]) -> None:
        """Fit dataset-level state (vocab / normalization stats) on TRAIN traces only."""

    @abstractmethod
    def build(self, spans: pd.DataFrame, progress: bool = True) -> Iterator[tuple[str, TraceSample]]:
        """Heavy compute, ONCE, over all traces. Streamable: yields ``(trace_id, sample)``.
        ``progress`` toggles this dataset's own build log/tqdm - turn it off when the caller drives
        a per-instance streaming build with its own progress reporting."""

    @abstractmethod
    def persist(self, samples: Iterator[tuple[str, TraceSample]], cache_dir: Path) -> None:
        """Write built samples to this type's store AND the ``traces`` Arrow id-map (graph ->
        SQLite ``graphs.db`` + id-list Arrow; vector/language -> data Arrow)."""

    def fit_columns(self) -> list[str] | None:
        """Span columns ``fit_streaming`` reads, for parquet column projection (``None`` = all)."""
        return None

    def fit_streaming(self, span_frames: Iterable[pd.DataFrame]) -> None:
        """Streaming counterpart of ``fit``: accumulate the fitted state over an iterator of
        per-instance TRAIN span frames, never pooling the whole dataset. Default: unsupported -
        graph and vector implement it; language overrides as a no-op (no fitted state)."""
        raise NotImplementedError(
            f"fit_streaming not implemented for encoder_type={self.encoder_type!r} "
            "(streaming cache build supports graph and vector)."
        )

    def fit_partial(self, span_frames: Iterable[pd.DataFrame]) -> Any:
        """Map step of a parallel fit (one call per shard): accumulate the fittable state over a SHARD
        of TRAIN frames and return a PICKLABLE, mergeable partial (no state set). Only types with
        ``parallel_fit_ok=True`` implement this (mirrors ``persist``/``merge_shards``). ``fit_streaming``
        on such a type must be exactly ``<finalize>(fit_partial(frames))`` so the sequential and
        parallel paths never drift."""
        raise NotImplementedError(
            f"fit_partial not implemented for encoder_type={self.encoder_type!r} (parallel fit supports vector)."
        )

    def fit_merge(self, partials: list[Any]) -> None:
        """Reduce step of a parallel fit (one call, over all shards): merge worker ``fit_partial``
        partials (in the given deterministic order) into this dataset's final fitted state."""
        raise NotImplementedError(
            f"fit_merge not implemented for encoder_type={self.encoder_type!r} (parallel fit supports vector)."
        )

    def merge_shards(self, shard_dirs: list[str], cache_dir: Path) -> None:
        """Merge per-worker shards (each a self-contained ``persist`` output) into the final store +
        ``traces`` Arrow id-map. Default: the Arrow ``traces``-dir merge below, shared by every type
        that persists via ``datasets.save_to_disk`` (vector, language). Graph overrides it (SQLite
        ``graphs.db``). Only reached when ``parallel_build_ok=True``."""
        self._merge_arrow_shard_dirs(shard_dirs, cache_dir)

    def _merge_arrow_shard_dirs(self, shard_dirs: list[str], cache_dir: Path) -> None:
        """Merge per-worker shards (each a ``persist`` output: an HF ``traces`` dir) into one
        multi-file ``traces`` dir by MOVING the shards' Arrow files (no re-encode, ~1x peak disk). The
        result is the layout ``save_to_disk(num_shards=N)`` emits, so ``load_from_disk`` concatenates
        the files at load; row order differs from a sequential build but the id-map absorbs it. A
        shard may itself hold several ``data-*.arrow`` (HF auto-shards a >500MB store), so all are
        globbed and globally renumbered. Schema-agnostic (features are read off the shards). Raises on
        a duplicate ``trace_id`` across shards; shards are deleted as consumed (~1x peak disk)."""
        if not shard_dirs:
            raise RuntimeError("merge_shards: no shards to merge")
        out = cache_dir / "traces"
        if out.exists():
            shutil.rmtree(out)
        if len(shard_dirs) == 1:  # nothing to merge - the shard IS a valid (possibly multi-file) dir
            shutil.move(str(Path(shard_dirs[0]) / "traces"), str(out))
            shutil.rmtree(shard_dirs[0], ignore_errors=True)
            return

        out.mkdir(parents=True)
        # Pass 1: dup-guard + gather each shard's arrow file(s); read the actual on-disk features off
        # the shards so the merged sidecar always matches the moved files.
        seen: set[str] = set()
        total = 0
        shard_files: list[tuple[str, list[Path]]] = []
        features: "hf_datasets.Features | None" = None
        for sd in shard_dirs:
            src = Path(sd) / "traces"
            part = hf_datasets.load_from_disk(str(src))
            if features is None:
                features = part.features
            for t in part["trace_id"]:  # scan only the id column for the dup guard (never the payload)
                if t in seen:
                    raise RuntimeError(f"duplicate trace_id across shards: {t!r}")
                seen.add(t)
            total += part.num_rows
            del part  # release the mmap before moving the files (same-fs move is a rename regardless)
            files = sorted(src.glob("data-*.arrow"))
            if not files:
                raise RuntimeError(f"shard {sd}: no data-*.arrow under {src}")
            shard_files.append((sd, files))

        # Pass 2: move every arrow file into one globally-renumbered multi-file layout.
        n_files = sum(len(f) for _, f in shard_files)
        data_files: list[str] = []
        for sd, files in shard_files:
            for f in files:
                fname = f"data-{len(data_files):05d}-of-{n_files:05d}.arrow"
                shutil.move(str(f), str(out / fname))
                data_files.append(fname)
            shutil.rmtree(sd, ignore_errors=True)  # free this shard before the next -> ~1x peak disk
        self._write_arrow_dir_metadata(out, data_files, features)
        logger.info("merge_shards: %d shards (%d files) -> %d rows in %s",
                    len(shard_dirs), n_files, total, out)

    @staticmethod
    def _write_arrow_dir_metadata(out: Path, data_files: list[str], features: "hf_datasets.Features") -> None:
        """Write the ``datasets``-library sidecars (``dataset_info.json`` + ``state.json``) so
        ``load_from_disk`` reads the Arrow file(s) written/moved by hand. On-disk Arrow dataset format,
        NOT anything bound for the HuggingFace Hub. ``features`` must match the actual Arrow columns
        (read off the shards). ``state.json`` mirrors the ``save_to_disk`` shape - a round-trip test
        pins it for this ``datasets`` version."""
        hf_datasets.DatasetInfo(features=features).write_to_directory(str(out))
        (out / "state.json").write_text(json.dumps({
            "_data_files": [{"filename": f} for f in data_files],
            "_fingerprint": hashlib.sha256("".join(data_files).encode()).hexdigest()[:16],
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": None,
        }))

    @abstractmethod
    def write_manifest(self, cache_dir: Path) -> None:
        """Post-build manifest (fingerprint, schema, versions) used to validate a cache."""

    @abstractmethod
    def save_state(self, cache_dir: Path) -> None:
        """Persist the fitted state to this type's conventional file (``state_filename``)."""

    @abstractmethod
    def cache_fingerprint(self) -> str:
        """Hash of the VALUE-affecting fit-config (e.g. make_undirected, normalizations, feature
        lists, lap_eig_k) - NOT the schema shape. The datamodule composes its own fields
        (query model, max_length, chunking, data_fraction) into the final cache-dir key.
        """

    # -- read-time ---------------------------------------------------------------
    @abstractmethod
    def load_state(self, path: Path) -> None:
        """Load the fitted state back from an explicit path (vocab / stats)."""

    @abstractmethod
    def model_input_spec(self) -> dict[str, Any]:
        """Fitted dims / vocab sizes the encoder needs at construction (``configure_model``)."""

    @abstractmethod
    def decode(self, raw_row: Any) -> TraceSample:
        """A raw store row -> a sample (graph: SQLite row -> TraceData; vector/lang: Arrow row)."""

    @abstractmethod
    def _get_row(self, idx: int) -> Any:
        """Fetch the raw store row at integer index ``idx`` (graph: SQLite; vector/lang: Arrow)."""

    @abstractmethod
    def empty(self) -> TraceSample:
        """A dummy/padding sample (used to pad a fixed-width batch)."""

    @abstractmethod
    def collate(
        self, samples: list[TraceSample | None], dense_keep: frozenset[str] | None = None
    ) -> TraceBatch:
        """Collate samples into an encoder-ready batch; ``None`` entries are padding.

        ``dense_keep`` is the target encoder's set of consumed dense structural attrs (see the graph
        dataset's :attr:`_DENSE_STRUCT_KEYS` / each encoder's ``uses_dense_struct``); collates that
        carry no such struct (vector / language) accept and ignore it. ``None`` = keep everything."""

    def attach(self, cache_dir: Path) -> None:
        """Open this dataset's store for reading: load fitted state, the ``traces`` Arrow, and
        build the ``trace_id -> row index`` map. Graph extends this to note the SQLite path."""
        if self.state_filename is not None:
            self.load_state(cache_dir / self.state_filename)
        self._trace_ds = hf_datasets.load_from_disk(str(cache_dir / "traces"))
        self._id_to_idx = {tid: i for i, tid in enumerate(self._trace_ds["trace_id"])}

    @property
    def id_to_idx(self) -> dict[str, int]:
        """``trace_id -> row index`` (populated by ``attach``). Read by task datasets to check
        their ids exist in the cache."""
        return self._id_to_idx

    @property
    def cache_label(self) -> str:
        """Human-readable cache-dir label (the datamodule scopes the cache under it). Default: the
        encoder type; vector/language append a model tag where the type alone is ambiguous."""
        return self.encoder_type

    def _apply_augment(self, sample: TraceSample) -> TraceSample:
        """Per-access train-time augmentation. Default no-op; graph applies SignFlip."""
        return sample

    def cache_is_valid(self, cache_dir: Path) -> bool:
        """Validate a persisted cache against this dataset via its manifest. Default: always
        valid (the relevant config lives in the cache-dir key). Overridden where a build can
        silently go stale vs the CODE without a key change - graph ``db_schema`` drift (#3)."""
        return True

    # -- torch.utils.data.Dataset (row-index access; the feature-store path is get_by_id) --
    def __len__(self) -> int:
        return len(self._id_to_idx)

    def __getitem__(self, idx: int) -> TraceSample:
        return self.decode(self._get_row(idx))
