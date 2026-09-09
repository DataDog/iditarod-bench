import hashlib
import json
import logging
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from iditarod.io import data_root_key
from iditarod.config import DEFAULT_DATA_ROOT
from typing import ClassVar

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from baselines.fd.data.batching import IndexDataset, index_loader, subsample
from baselines.fd.data.splits import DEFAULT_SPLIT_SEED, active_cells, fd_train_val_split
from baselines.fd.data.trace_cells import build_trace_cells, iter_instance_spans
from baselines.trace_encoder.data.batching import DistributedLoadBalancedSampler
from baselines.trace_encoder.data.dataset import TraceDataset
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.trace_encoder.data.language import LanguageTraceDataset
from iditarod.fd.data import load_fd_data, load_instance_traces

logger = logging.getLogger(__name__)

CACHE_ROOT = Path("data/cache")
_LANGUAGE_BUILD_SHARDS_PER_WORKER = 4
_UNSET = object()  # distinguishes "cap not given" from an explicit cap=None


class _TraceSplit:
    """Per-split trace-set cells. ``collate`` builds a cheap per-cell index (trace ids plus the
    instance ``segment`` each trace belongs to) and NOT the trace tensors, so step peak RAM is
    bounded by the model's read chunk rather than by the (uncapped) trace count."""

    def __init__(
        self,
        instance_ids: list[str],
        labels: np.ndarray,
        present: np.ndarray,
        cell_names: tuple[str, ...],
        cell_tids: list[dict[str, list[str]]],
    ):
        self.instance_ids = instance_ids
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.present = torch.tensor(present, dtype=torch.float32)  # (N, n_cells)
        self.cell_names = cell_names
        self.cell_tids = cell_tids

    def __len__(self) -> int:
        return len(self.instance_ids)

    def collate(self, idx: list[int]) -> dict:
        cells = {}
        for col, name in enumerate(self.cell_names):
            ids, segment = [], []
            # Instance-major, so ``segment`` comes out sorted ascending: the set pools group this
            # flat bag with to_dense_batch, which only groups correctly on ascending segments.
            for local_i, inst_i in enumerate(idx):
                for tid in self.cell_tids[inst_i][name]:
                    ids.append(tid)
                    segment.append(local_i)
            cells[name] = {
                "ids": ids,
                "segment": torch.tensor(segment, dtype=torch.long),
                "present": self.present[idx, col],
            }
        return {
            "cells": cells,
            "labels": self.labels[list(idx)],
            "instance_ids": [self.instance_ids[i] for i in idx],
        }


class FDTraceDataModule(L.LightningDataModule):
    """Trace side of ``FDDataModule``, not an entry point on its own. Trace samples are built once
    into an on-disk store (``prepare_data``), attached by ``setup``, then read lazily per batch via
    ``get_by_id``, so memory stays bounded. Encoder-agnostic via ``build_trace_dataset``
    (graph / set / vector / language)."""

    split_seed: ClassVar[int] = DEFAULT_SPLIT_SEED

    def __init__(
        self,
        subtask: str,
        trace_encoder_cfg,
        seed: int = 0,
        version: str | None = None,
        batch_size: int = 32,
        val_ratio: float = 0.15,
        val_split: str = "temporal",
        val_temporal_weeks: float = 2.0,
        val_downsample_neg_rate: float | None = None,
        traces_per_cell: int | None = None,
        data_fraction: float = 1.0,
        test_data_fraction: float = 1.0,
        dataloader_num_workers: int = 0,
        force_rebuild_cache: bool = False,
        build_workers: int = 0,
        data_root: str | Path | None = None,
        download: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.subtask = subtask
        self.trace_encoder_cfg = trace_encoder_cfg
        self.seed = seed
        self.version = version
        self.data_root = Path(data_root or DEFAULT_DATA_ROOT).expanduser().resolve()
        self.download = download
        self.batch_size = batch_size
        self.val_ratio = val_ratio
        self.val_split = val_split
        self.val_temporal_weeks = val_temporal_weeks
        self.val_downsample_neg_rate = val_downsample_neg_rate
        self.traces_per_cell = traces_per_cell
        self.data_fraction = data_fraction
        self.test_data_fraction = test_data_fraction
        self.dataloader_num_workers = dataloader_num_workers
        self.force_rebuild_cache = force_rebuild_cache
        # >1 shards the sample build across processes (graph only), 0 or 1 builds sequentially.
        self.build_workers = build_workers

        self.cells_used: tuple[str, ...] = active_cells(subtask)
        self.ds: TraceDataset | None = None
        self.train_set: _TraceSplit | None = None
        self.val_set: _TraceSplit | None = None
        self.test_set: _TraceSplit | None = None
        self.val_labels_df: pd.DataFrame | None = None
        self.test_labels_df: pd.DataFrame | None = None
        self.pos_weight: float = 1.0

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def prepare_data(self) -> None:
        """Build the local store and this split's cells (rank 0 only). The store is immutable, written once and never appended to, so a second cap or
        split only ever adds a cheap cells directory beside it."""
        store_dir, split_dir = self._store_dir(), self._split_dir()
        if self.force_rebuild_cache:
            for d in (store_dir, split_dir):
                if d.exists():
                    logger.info("force_rebuild_cache=True - removing %s", d)
                    shutil.rmtree(d)

        if self._store_ready():
            logger.info("trace store ready (local): %s", store_dir)
        else:
            self._build_store(store_dir)

        if self._split_ready():
            logger.info("trace cells ready (local): %s", split_dir)
            return
        self._build_cells_only(split_dir)

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        store_dir, split_dir = self._store_dir(), self._split_dir()
        if not (self._store_ready() and self._split_ready()):
            raise RuntimeError(
                f"trace cache not found (store={store_dir}, split={split_dir}). "
                "prepare_data() must run before setup()."
            )

        self.ds = build_trace_dataset(self.trace_encoder_cfg)
        self.ds.attach(store_dir)
        if not self.ds.cache_is_valid(store_dir):
            raise RuntimeError(
                f"Trace store {store_dir} fails manifest validation (schema drift vs current "
                "code) - rebuild with force_rebuild_cache=True."
            )

        self.train_set = self._load_split(split_dir, "train")
        self.val_set = self._load_split(split_dir, "val")
        self.test_set = self._load_split(split_dir, "test")
        self._assert_cells_are_in_store()
        self.val_labels_df = self._labels_df(self.val_set)
        self.test_labels_df = self._labels_df(self.test_set)

        y = self.train_set.labels
        n_pos = float((y == 1).sum())
        self.pos_weight = float((y == 0).sum() / n_pos) if n_pos > 0 else 1.0
        logger.info(
            "FDTraceDataModule: %d/%d/%d instances (train/val/test), %d cached traces",
            len(self.train_set), len(self.val_set), len(self.test_set), len(self.ds),
        )

    def _assert_cells_are_in_store(self) -> None:
        """Every trace a cell references must exist in the store. Store and cells are separate
        artefacts, so a mismatched pair would otherwise surface as a KeyError deep in a training
        step, or be masked by a stale directory."""
        have = self.ds._id_to_idx
        for name, split in (("train", self.train_set), ("val", self.val_set), ("test", self.test_set)):
            missing = [t for cell in split.cell_tids for tids in cell.values() for t in tids if t not in have]
            if missing:
                raise RuntimeError(
                    f"{len(missing)} trace ids in the {name} cells are absent from the store "
                    f"{self._store_dir()} (e.g. {missing[:3]}). Rebuild with force_rebuild_cache=True."
                )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False)

    # ------------------------------------------------------------------
    # Cache build
    # ------------------------------------------------------------------

    def _split_labels(self):
        """(train, val, test) label frames for THIS split, after data_fraction subsampling."""
        data = load_fd_data(self.subtask, version=self.version, data_root=self.data_root, download=self.download)
        train_labels, val_labels = fd_train_val_split(
            data["train_labels"], self.val_split, val_ratio=self.val_ratio, seed=self.split_seed,
            val_temporal_weeks=self.val_temporal_weeks,
            val_downsample_neg_rate=self.val_downsample_neg_rate,
        )
        test_labels = data["test_labels"]
        if self.data_fraction < 1.0:
            train_labels = subsample(train_labels, self.data_fraction)
            val_labels = subsample(val_labels, self.data_fraction)
        if self.test_data_fraction < 1.0:
            test_labels = subsample(test_labels, self.test_data_fraction)
        return train_labels, val_labels, test_labels

    def _universe_labels(self) -> pd.DataFrame:
        """Every labelled instance, BEFORE any split. The store is built over this so it is a superset
        for any split: val-negative downsampling drops instances as a function of the split seed, so a
        store built from one split's union is not a superset for another."""
        data = load_fd_data(self.subtask, version=self.version, data_root=self.data_root, download=self.download)
        train_labels, test_labels = data["train_labels"], data["test_labels"]
        if self.data_fraction < 1.0:
            train_labels = subsample(train_labels, self.data_fraction)
        if self.test_data_fraction < 1.0:
            test_labels = subsample(test_labels, self.test_data_fraction)
        return pd.concat([train_labels, test_labels], ignore_index=True)

    def _build_store(self, store_dir: Path) -> None:
        """Build the immutable per-trace store plus the fitted state it was built under.

        Universal encoders build over the uncapped pre-split universe. Split-dependent encoders
        build only the selected train/val/test cells at this cap; this includes language encoders,
        whose tokenisation is fit-free but whose universal FD corpus would be prohibitively large.
        """
        ds = build_trace_dataset(self.trace_encoder_cfg)
        universal = self._store_is_universal()
        logger.info("Building trace store (%s) -> %s", "universe" if universal else "split-specific", store_dir)

        if universal:
            # cap=None on purpose: a capped store would be silently reused by a later uncapped run.
            groups = [("universe", self._build_cells("universe", self._universe_labels(),
                                                     self.cells_used, cap=None))]
            fit_cells = groups[0][1]
        else:
            train_labels, val_labels, test_labels = self._split_labels()
            groups = [(n, self._build_cells(n, lb, self.cells_used))
                      for n, lb in (("train", train_labels), ("val", val_labels), ("test", test_labels))]
            fit_cells = groups[0][1]

        store_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Fitting %s vocab over %d instances...", ds.encoder_type, len(fit_cells.instance_ids))
        if ds.parallel_fit_ok and self.build_workers > 1:
            self._fit_parallel(ds, fit_cells, self.build_workers)
        else:
            ds.fit_streaming(iter_instance_spans(
                self.subtask, self.version, fit_cells,
                data_root=self.data_root, download=self.download,
                columns=ds.fit_columns(), log_label="Fitting vocab",
            ))
        ds.save_state(store_dir)

        n_instances = sum(len(cells.instance_ids) for _, cells in groups)
        workers = self.build_workers if (ds.parallel_build_ok and self.build_workers > 1) else 1
        if workers > 1:
            self._build_persist_parallel(ds, store_dir, groups, workers)
        else:
            logger.info("Building + persisting trace samples streaming over %d instances...", n_instances)
            ds.persist(self._iter_built(ds, groups), store_dir)
        # Manifest + _COMPLETE last, so a crash never leaves a directory that reads as usable.
        ds.write_manifest(store_dir)
        (store_dir / "_COMPLETE").touch()
        logger.info("trace store complete -> %s", store_dir)

    def _build_cells_only(self, split_dir: Path) -> None:
        """Cells for this split and cap. Cheap metadata beside an already-built store."""
        train_labels, val_labels, test_labels = self._split_labels()
        logger.info("Assigning trace cells (train=%d, val=%d, test=%d instances) -> %s",
                    len(train_labels), len(val_labels), len(test_labels), split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        for name, labels in (("train", train_labels), ("val", val_labels), ("test", test_labels)):
            self._save_cells(split_dir, name, self._build_cells(name, labels, self.cells_used))
        (split_dir / "_COMPLETE").touch()

    def _build_persist_parallel(self, ds: TraceDataset, cache_dir: Path, splits, workers: int) -> None:
        """Build the samples in parallel: partition instances greedily by trace count, build one
        shard each, then merge. Workers rebuild the fitted dataset from on-disk state, so no live
        object or handle is pickled and RAM per worker stays at one instance plus one chunk."""
        items = [
            (iid, [t for tids in cells.cell_tids[i].values() for t in tids])
            for _, cells in splits
            for i, iid in enumerate(cells.instance_ids)
        ]
        items = [it for it in items if it[1]]  # drop instances with no kept traces
        n_shards = _parallel_build_shard_count(ds, len(items), workers)
        groups = _greedy_partition(items, n_shards)
        tmp = cache_dir / "tmp_shards"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        shard_dirs = [str(tmp / f"shard_{w}") for w in range(len(groups))]
        tasks = [
            (self.trace_encoder_cfg, self.subtask, self.version, g, str(cache_dir), sd, self.data_root, self.download)
            for g, sd in zip(groups, shard_dirs)
        ]
        logger.info(
            "Parallel build: %d instances over %d shards / %d workers "
            "(greedy by trace count)...",
            len(items), len(groups), workers,
        )
        built = _run_in_build_pool(_build_shard_worker, tasks, workers)
        ds.merge_shards(built, cache_dir)
        shutil.rmtree(tmp)

    def _fit_parallel(self, ds: TraceDataset, train_cells, workers: int) -> None:
        """Fit in parallel: one fit partial per instance group, reduced by ``fit_merge``. Matches a
        sequential ``fit_streaming`` exactly on the vocabulary, and up to float-summation order on
        the per-path statistics."""
        items = [
            (iid, [t for tids in train_cells.cell_tids[i].values() for t in tids])
            for i, iid in enumerate(train_cells.instance_ids)
        ]
        items = [it for it in items if it[1]]  # drop instances with no kept traces
        groups = _greedy_partition(items, workers)
        columns = ds.fit_columns()
        tasks = [(self.trace_encoder_cfg, self.subtask, self.version, g, columns, self.data_root, self.download) for g in groups]
        logger.info(
            "Parallel fit: %d instances over %d workers (greedy by trace count)...",
            len(items), len(groups),
        )
        partials = _run_in_build_pool(_fit_partial_worker, tasks, len(groups))
        ds.fit_merge(partials)

    def _iter_built(self, ds: TraceDataset, splits):
        """Stream ``(trace_id, sample)`` per instance across splits, reading full columns rather
        than the fit pass's projection."""
        for split, cells in splits:
            for spans in iter_instance_spans(
                self.subtask, self.version, cells, data_root=self.data_root, download=self.download, log_label=f"Building samples ({split})"
            ):
                yield from ds.build(spans, progress=False)

    def _build_cells(self, split: str, labels: pd.DataFrame, cell_names: tuple[str, ...],
                     cap: int | None = _UNSET):
        # One RNG per split (so train sampling differs from val/test), seeded from a STABLE hash and
        # not Python's salted hash(), so the sampled subset is reproducible and the cache key pins it.
        sample_seed = int(hashlib.sha256(f"{self.split_seed}:{split}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(sample_seed)
        cap = self.traces_per_cell if cap is _UNSET else cap
        return build_trace_cells(labels, self.subtask, self.version, cell_names, cap, rng, data_root=self.data_root, download=self.download)

    # ------------------------------------------------------------------
    # Cache I/O
    # ------------------------------------------------------------------

    @staticmethod
    def _save_cells(cache_dir: Path, name: str, cells) -> None:
        (cache_dir / f"{name}_cells.json").write_text(json.dumps({
            "instance_ids": cells.instance_ids,
            "labels": cells.labels.tolist(),
            "present": cells.present.tolist(),
            "cell_names": list(cells.cell_names),
            "cell_tids": cells.cell_tids,
        }))

    def _load_split(self, cache_dir: Path, name: str) -> _TraceSplit:
        meta = json.loads((cache_dir / f"{name}_cells.json").read_text())
        return _TraceSplit(
            instance_ids=meta["instance_ids"],
            labels=np.asarray(meta["labels"]),
            present=np.asarray(meta["present"], dtype=bool),
            cell_names=tuple(meta["cell_names"]),
            cell_tids=meta["cell_tids"],
        )

    @staticmethod
    def _labels_df(split: _TraceSplit) -> pd.DataFrame:
        return pd.DataFrame({"instance_id": split.instance_ids, "label": split.labels.int().tolist()})

    def _cache_root_for_encoder(self) -> Path:
        return CACHE_ROOT / "fd" / f"v{self.version}" / data_root_key(self.data_root) / self.subtask / "FDTraceDataModule" / \
            self.trace_encoder_cfg.encoder_type

    def _store_dir(self) -> Path:
        """Per-trace store. Shared across caps and splits when the encoder fits nothing on train."""
        return self._cache_root_for_encoder() / "stores" / self._store_key()

    def _split_dir(self) -> Path:
        """Split-dependent cells beside the reusable per-trace store."""
        return self._cache_root_for_encoder() / "splits" / self._store_key() / self._split_key()

    def _store_key(self) -> str:
        ds = build_trace_dataset(self.trace_encoder_cfg)
        return store_cache_key(
            ds.encoder_type, ds.cache_fingerprint(), ds.state_is_split_dependent,
            cap=self.traces_per_cell, split_seed=self.split_seed, val_split=self.val_split,
            val_ratio=self.val_ratio, val_temporal_weeks=self.val_temporal_weeks,
            val_downsample_neg_rate=self.val_downsample_neg_rate,
            data_fraction=self.data_fraction, test_data_fraction=self.test_data_fraction,
        )

    def _split_key(self) -> str:
        return split_cache_key(
            cap=self.traces_per_cell, split_seed=self.split_seed, val_split=self.val_split,
            val_ratio=self.val_ratio, val_temporal_weeks=self.val_temporal_weeks,
            val_downsample_neg_rate=self.val_downsample_neg_rate,
        )

    def _store_is_universal(self) -> bool:
        """Whether the store is built over the FULL pre-split, uncapped label universe. True exactly
        when the dataset explicitly declares that its store can serve every cap and split with no
        append and no mutation."""
        if self.data_fraction < 1.0 or self.test_data_fraction < 1.0:
            # Subsampling takes a prefix AFTER the split, so a pre-split prefix is NOT a superset of
            # it. Fall back to a split-specific store rather than build one that misses trace ids.
            return False
        return not build_trace_dataset(self.trace_encoder_cfg).state_is_split_dependent

    def _store_ready(self) -> bool:
        return (self._store_dir() / "_COMPLETE").exists()

    def _split_ready(self) -> bool:
        return (self._split_dir() / "_COMPLETE").exists()


    def _embedding_cache_root(self) -> Path:
        """Where a frozen LanguageEncoder's embedding cache lives. FD-GLOBAL (task + version, NOT
        subtask), so embeddings can be reused across subtasks with the same source tree.
        The model-keyed dirname lives under it."""
        return CACHE_ROOT / "fd" / f"v{self.version}" / data_root_key(self.data_root) / "embeddings"


    def _loader(self, split: _TraceSplit, shuffle: bool) -> DataLoader:
        if self.trace_encoder_cfg.batching_strategy == "chunk_balanced":
            trainer = self.trainer
            return self._chunk_balanced_loader(
                split,
                split.collate,
                num_replicas=trainer.world_size if trainer is not None else 1,
                rank=trainer.global_rank if trainer is not None else 0,
                shuffle=shuffle,
            )
        return index_loader(len(split), split.collate, batch_size=self.batch_size,
                            shuffle=shuffle, num_workers=self.dataloader_num_workers)

    def _chunk_balanced_loader(
        self,
        split: _TraceSplit,
        collate_fn,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool,
    ) -> DataLoader:
        dataset = IndexDataset(len(split))
        sampler = self._chunk_balanced_sampler(
            split,
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=self.dataloader_num_workers,
            persistent_workers=self.dataloader_num_workers > 0,
            collate_fn=collate_fn,
        )

    def _chunk_balanced_sampler(
        self,
        split: _TraceSplit,
        dataset: IndexDataset,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
    ) -> DistributedLoadBalancedSampler:
        if not isinstance(self.ds, LanguageTraceDataset):
            raise TypeError("chunk_balanced batching requires LanguageTraceDataset")

        chunk_loads = self._instance_chunk_loads(split)
        if rank == 0:
            logger.info(
                "FD chunk-balanced sampler: instances=%s shuffle=%s "
                "chunks[min/mean/max]=%d/%.1f/%d replicas=%d batch_size=%d",
                f"{len(chunk_loads):,}",
                shuffle,
                min(chunk_loads),
                float(np.mean(chunk_loads)),
                max(chunk_loads),
                num_replicas,
                self.batch_size,
            )
        return DistributedLoadBalancedSampler(
            dataset,
            chunk_loads,
            self.batch_size,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=self.seed,
        )

    def _instance_chunk_loads(self, split: _TraceSplit) -> list[int]:
        trace_ids = list(dict.fromkeys(
            trace_id
            for instance_cells in split.cell_tids
            for cell_name in split.cell_names
            for trace_id in instance_cells[cell_name]
        ))
        counts_by_id = dict(zip(trace_ids, self.ds.chunk_counts(trace_ids)))
        return [
            sum(
                counts_by_id[trace_id]
                for cell_name in split.cell_names
                for trace_id in instance_cells[cell_name]
            )
            for instance_cells in split.cell_tids
        ]


# ======================================================================================
# Cache keys. What enters a key is what changes the artefact, so a run reuses another run's work
# only when the two are genuinely interchangeable.
# ======================================================================================

def store_cache_key(
    encoder_type: str, fingerprint: str, split_dependent: bool, *,
    cap: int | None, split_seed: int, val_split: str, val_ratio: float,
    val_temporal_weeks: float, val_downsample_neg_rate: float | None,
    data_fraction: float, test_data_fraction: float,
) -> str:
    """Key for the per-trace STORE (trace_id -> features). ``cap`` and the split knobs only choose
    WHICH trace ids the cells reference, so they enter the key for split-scoped stores."""
    key = f"{encoder_type}:{fingerprint}:data_fraction={data_fraction}:test_data_fraction={test_data_fraction}"
    if split_dependent:
        key += ":" + _split_terms(cap=cap, split_seed=split_seed, val_split=val_split, val_ratio=val_ratio,
                                  val_temporal_weeks=val_temporal_weeks,
                                  val_downsample_neg_rate=val_downsample_neg_rate)
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def split_cache_key(
    *, cap: int | None, split_seed: int, val_split: str, val_ratio: float,
    val_temporal_weeks: float, val_downsample_neg_rate: float | None,
) -> str:
    """Key for the CELLS (which trace ids sit in which cell of which split). Cheap to rebuild."""
    return hashlib.sha256(_split_terms(
        cap=cap, split_seed=split_seed, val_split=val_split, val_ratio=val_ratio,
        val_temporal_weeks=val_temporal_weeks, val_downsample_neg_rate=val_downsample_neg_rate,
    ).encode()).hexdigest()[:12]


def _split_terms(*, cap, split_seed, val_split, val_ratio, val_temporal_weeks, val_downsample_neg_rate) -> str:
    terms = f"val_ratio={val_ratio}:split_seed={split_seed}:cap={cap}"
    # The temporal-only knobs enter the key only under val_split="temporal", so a service_disjoint
    # key never moves when they change.
    if val_split != "service_disjoint":
        terms += f":val_split={val_split}:val_weeks={val_temporal_weeks}:val_neg_rate={val_downsample_neg_rate}"
    return terms


# ======================================================================================
# Parallel build workers are top-level (picklable) for stdlib multiprocessing's
# spawn start method. Workers use the same local source tree.
# ======================================================================================

def _init_build_worker() -> None:
    """Per-worker init: pin BLAS/torch to 1 thread so W CPU-bound workers don't oversubscribe the
    node (W procs x cpu_count threads = thrash). Env is also set in the parent pre-spawn (inherited)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        torch.set_num_threads(1)
    except Exception:  # pragma: no cover - defensive
        pass


def _build_shard_worker(task: tuple) -> str:
    """Rebuild the fitted dataset from disk state (NOT pickled across processes), build this group's
    graphs, and ``persist`` to ``shard_dir``. No built tensors cross the process boundary."""
    cfg, subtask, version, items, state_dir, shard_dir, data_root, download = task
    ds = build_trace_dataset(cfg)
    if ds.state_filename is not None:  # language has no fitted state -> nothing to load (mirrors attach)
        ds.load_state(Path(state_dir) / ds.state_filename)

    def _gen():
        for iid, kept in items:
            keep = set(kept)
            if not keep:
                continue
            traces = load_instance_traces(subtask, iid, version, data_root=data_root, download=download)
            traces["trace_id"] = iid + "/" + traces["trace_id"].astype(str)
            yield from ds.build(traces[traces["trace_id"].isin(keep)], progress=False)

    Path(shard_dir).mkdir(parents=True, exist_ok=True)
    ds.persist(_gen(), Path(shard_dir))
    return shard_dir


def _fit_partial_worker(task: tuple):
    """Fit counterpart of ``_build_shard_worker``: stream this group's train instances and return a
    picklable fit partial. Rebuilds the UNfitted dataset, since this pass is what makes the state."""
    cfg, subtask, version, items, columns, data_root, download = task
    ds = build_trace_dataset(cfg)

    def _frames():
        for iid, kept in items:
            keep = set(kept)
            if not keep:
                continue
            traces = load_instance_traces(subtask, iid, version, columns=columns, data_root=data_root, download=download)
            traces["trace_id"] = iid + "/" + traces["trace_id"].astype(str)
            yield traces[traces["trace_id"].isin(keep)]

    return ds.fit_partial(_frames())


def _greedy_partition(items: list[tuple], n_bins: int) -> list[list[tuple]]:
    """Balance instances across ``n_bins`` workers by kept-trace count (FD trace counts vary 10-100x,
    so round-robin would leave a straggler). Sort desc, assign each to the currently-lightest bin."""
    bins: list[list[tuple]] = [[] for _ in range(n_bins)]
    totals = [0] * n_bins
    for it in sorted(items, key=lambda x: len(x[1]), reverse=True):
        j = min(range(n_bins), key=lambda b: totals[b])
        bins[j].append(it)
        totals[j] += len(it[1])
    return [b for b in bins if b]


def _parallel_build_shard_count(ds: object, n_items: int, n_workers: int) -> int:
    """Over-partition language builds so the process pool can dynamically absorb text-length
    stragglers. Trace count is a useful first-order cost estimate, but language tokenization also
    varies with raw text length; one static shard per worker leaves most workers idle in the tail.
    Other encoders retain one shard per worker to avoid repeated dataset setup without evidence
    that they need the extra scheduling granularity.
    """
    multiplier = _LANGUAGE_BUILD_SHARDS_PER_WORKER if isinstance(ds, LanguageTraceDataset) else 1
    return min(n_items, n_workers * multiplier)


def _run_in_build_pool(fn, tasks: list, n_workers: int) -> list:
    """Map ``fn`` over ``tasks`` in a spawn pool with BLAS/torch pinned to 1 thread (W CPU-bound
    workers x cpu_count threads would thrash). Results come back in task order, so the caller's
    reduce (merge_shards / fit_merge) is deterministic."""
    if not tasks:  # no instances with kept traces -> ProcessPoolExecutor(max_workers=0) would raise
        return []
    prev = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx,
                                 initializer=_init_build_worker) as ex:
            return list(ex.map(fn, tasks))  # raises if any worker errored
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
