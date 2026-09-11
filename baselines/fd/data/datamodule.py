from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader

from baselines.fd.data.batching import index_loader
from baselines.fd.data.splits import active_cells
from baselines.fd.data.metric_datamodule import FDMetricDataModule
from baselines.fd.data.trace_datamodule import FDTraceDataModule

MODALITIES = ("metric", "trace", "metric_trace")


class _ModalityCollate:
    """Slices whichever per-split collections exist into one batch.

    A top-level callable, not a closure, so DataLoader workers can pickle it when num_workers>0.
    """

    def __init__(self, modality: str, trace_split=None, metric_set=None):
        self.modality = modality
        self.trace_split = trace_split
        self.metric_set = metric_set

    def __call__(self, idx: list[int]) -> dict:
        if self.modality == "metric":
            return self.metric_set.collate(idx)
        if self.modality == "trace":
            return self.trace_split.collate(idx)
        # Both splits share instance order (asserted in setup), so one idx list slices both aligned.
        t = self.trace_split.collate(idx)
        m = self.metric_set.collate(idx)
        return {
            "trace_cells": t["cells"], "metric_cells": m["cells"], "scalars": m["scalars"],
            "labels": t["labels"], "instance_ids": t["instance_ids"],
        }


class FDDataModule(L.LightningDataModule):
    """One datamodule for all three FD modalities. ``modality`` selects which sub-datamodules are
    constructed and therefore which keys a batch carries (see ``_ModalityCollate``)."""

    def __init__(
        self,
        subtask: str,
        modality: str = "metric_trace",
        trace_encoder_cfg=None,
        seed: int = 0,
        version: str | None = None,
        batch_size: int = 32,
        val_ratio: float = 0.15,
        val_split: str = "temporal",
        val_temporal_weeks: float = 2.0,
        val_downsample_neg_rate: float | None = None,
        n_pre: int | None = None,
        channels: str = "all",
        scalars: list[str] | None = None,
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
        if modality not in MODALITIES:
            raise ValueError(f"Unknown modality {modality!r}; expected one of {MODALITIES}")
        if modality != "metric" and trace_encoder_cfg is None:
            raise ValueError(f"modality={modality!r} needs a trace_encoder_cfg")
        self.modality = modality
        common = dict(
            data_root=data_root, download=download,
            subtask=subtask, seed=seed, version=version, batch_size=batch_size,
            val_ratio=val_ratio, val_split=val_split, val_temporal_weeks=val_temporal_weeks,
            val_downsample_neg_rate=val_downsample_neg_rate,
            data_fraction=data_fraction, test_data_fraction=test_data_fraction,
            dataloader_num_workers=dataloader_num_workers,
        )
        self.trace_dm = None if modality == "metric" else FDTraceDataModule(
            trace_encoder_cfg=trace_encoder_cfg, traces_per_cell=traces_per_cell,
            force_rebuild_cache=force_rebuild_cache, build_workers=build_workers,
            **common,
        )
        self.metric_dm = None if modality == "trace" else FDMetricDataModule(
            n_pre=n_pre, channels=channels, scalars=scalars,
            force_rebuild_cache=force_rebuild_cache, **common,
        )
        self.batch_size = batch_size
        self.dataloader_num_workers = dataloader_num_workers
        self.cells_used: tuple[str, ...] = active_cells(subtask)
        self.pos_weight: float = 1.0
        self.feature_dim: int = 0        # flattened metric-cell dim, for the head
        self.n_scalars: int = len(scalars or ())
        self.val_labels_df = None        # label frames the runner merges predictions against
        self.test_labels_df = None

    def prepare_data(self) -> None:
        if self.trace_dm is not None:
            self.trace_dm.prepare_data()  # on-disk trace cache (rank 0), metric is in-memory

    def setup(self, stage: str | None = None) -> None:
        for dm in (self.trace_dm, self.metric_dm):
            if dm is not None:
                dm.setup(stage)
        if self.modality == "metric_trace":
            self._assert_modalities_aligned()

        primary = self.trace_dm or self.metric_dm
        self.pos_weight = primary.pos_weight
        labels_from = self.metric_dm or self.trace_dm
        self.val_labels_df = labels_from.val_labels_df
        self.test_labels_df = labels_from.test_labels_df
        if self.metric_dm is not None:
            self.feature_dim = self.metric_dm.feature_dim
            self.n_scalars = self.metric_dm.n_scalars
            self.n_variates = self.metric_dm.n_variates

    def _assert_modalities_aligned(self) -> None:
        """Both sub-dms split from the same seed with matched subsampling and drop no instance, so the
        splits must match in set AND order. Batches carry trace labels while eval merges metric frames."""
        for split in ("train_set", "val_set", "test_set"):
            t = getattr(self.trace_dm, split)
            m = getattr(self.metric_dm, split)
            assert t.instance_ids == m.instance_ids, (
                f"FD fusion {split}: trace/metric instance_ids misaligned "
                f"({len(t.instance_ids)} vs {len(m.instance_ids)})"
            )
            assert torch.equal(t.labels, m.labels), \
                f"FD fusion {split}: trace/metric labels differ despite aligned ids"

    # -- trace cache + embedding-cache lifecycle, probed by the classifier's configure_model --
    def _store_dir(self):
        return self.trace_dm._store_dir()

    def _embedding_cache_root(self):
        return self.trace_dm._embedding_cache_root()


    def train_dataloader(self) -> DataLoader:
        return self._loader("train_set", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val_set", shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        return self._loader("test_set", shuffle=False)

    def _loader(self, split: str, shuffle: bool) -> DataLoader:
        trace_split = getattr(self.trace_dm, split) if self.trace_dm is not None else None
        metric_set = getattr(self.metric_dm, split) if self.metric_dm is not None else None
        n = len(trace_split if trace_split is not None else metric_set)
        collate = _ModalityCollate(self.modality, trace_split, metric_set)
        if (
            self.trace_dm is not None
            and self.trace_dm.trace_encoder_cfg.batching_strategy == "chunk_balanced"
        ):
            trainer = self.trainer
            return self.trace_dm._chunk_balanced_loader(
                trace_split,
                collate,
                num_replicas=trainer.world_size if trainer is not None else 1,
                rank=trainer.global_rank if trainer is not None else 0,
                shuffle=shuffle,
            )
        return index_loader(n, collate, batch_size=self.batch_size, shuffle=shuffle,
                            num_workers=self.dataloader_num_workers)
