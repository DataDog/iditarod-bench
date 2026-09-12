from pathlib import Path

from typing import ClassVar

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.fd.data.batching import index_loader, subsample
from baselines.fd.data.splits import CELLS, DEFAULT_SPLIT_SEED, active_cells, fd_train_val_split
from baselines.fd.data.time_series_cells import (
    TimeSeriesCells,
    apply_channels,
    build_time_series_cells,
    build_scalar_features,
)
from iditarod.fd.data import load_fd_data

_CELL_COL = {name: j for j, name in enumerate(CELLS)}


class _CellTensors:
    """Holds the per-cell tensors for one split. ``collate`` slices a batch by index."""

    def __init__(self, cells: TimeSeriesCells, cell_names: tuple[str, ...], scalars: np.ndarray):
        self.instance_ids = cells.instance_ids
        self.labels = torch.tensor(cells.labels, dtype=torch.float32)
        self.scalars = torch.tensor(scalars, dtype=torch.float32)  # (N, n_scalars)
        present = torch.tensor(cells.present)  # (N, 3) bool
        self.n_var = cells.baseline_pre.shape[1]
        self.cell_names = cell_names
        self.cells = {}
        for name in cell_names:
            arr = getattr(cells, name)  # (N, C, T)
            self.cells[name] = {
                "target": torch.tensor(np.nan_to_num(arr, nan=0.0), dtype=torch.float32),
                "mask": torch.tensor(np.isfinite(arr)),
                "present": present[:, _CELL_COL[name]].to(torch.float32),
            }

    def __len__(self) -> int:
        return len(self.instance_ids)

    def collate(self, idx: list[int]) -> dict:
        sel = torch.tensor(idx)
        batch_cells = {}
        for name in self.cell_names:
            c = self.cells[name]
            batch_cells[name] = {
                "target": c["target"][sel],
                "mask": c["mask"][sel],
                "series_ids": torch.zeros(len(sel), self.n_var, dtype=torch.long),
                "present": c["present"][sel],
            }
        return {
            "cells": batch_cells,
            "scalars": self.scalars[sel],
            "labels": self.labels[sel],
            "instance_ids": [self.instance_ids[i] for i in idx],
        }


class FDTimeSeriesDataModule(L.LightningDataModule):
    """Time-series side of ``FDDataModule``, not an entry point on its own.
    Builds the canary time-series cells per split and serves them as batched tensors."""

    split_seed: ClassVar[int] = DEFAULT_SPLIT_SEED

    def __init__(
        self,
        subtask: str,
        version: str | None = None,
        batch_size: int = 32,
        val_ratio: float = 0.15,
        val_split: str = "temporal",
        val_temporal_weeks: float = 2.0,
        val_downsample_neg_rate: float | None = None,
        n_pre: int | None = None,
        channels: str = "all",
        scalars: list[str] | None = None,
        force_rebuild_cache: bool = False,
        data_fraction: float = 1.0,
        test_data_fraction: float = 1.0,
        dataloader_num_workers: int = 0,
        data_root: str | Path | None = None,
        download: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.subtask = subtask
        self.version = version
        self.data_root = data_root
        self.download = download
        self.batch_size = batch_size
        self.val_ratio = val_ratio
        self.val_split = val_split
        self.val_temporal_weeks = val_temporal_weeks
        self.val_downsample_neg_rate = val_downsample_neg_rate
        self.n_pre = n_pre
        self.channels = channels
        self.scalar_names = tuple(scalars or ())
        self.force_rebuild_cache = force_rebuild_cache
        self.data_fraction = data_fraction
        self.test_data_fraction = test_data_fraction
        self.dataloader_num_workers = dataloader_num_workers

        self.cells_used: tuple[str, ...] = active_cells(subtask)
        self.train_set: _CellTensors | None = None
        self.val_set: _CellTensors | None = None
        self.test_set: _CellTensors | None = None
        self.val_labels_df = None
        self.test_labels_df = None
        self.pos_weight: float = 1.0
        self.n_variates: int = 0
        self.feature_dim: int = 0  # flattened dim of the active cells (for the MLP head)
        self.n_scalars: int = len(self.scalar_names)

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        data = load_fd_data(self.subtask, version=self.version, data_root=self.data_root, download=self.download)
        train_labels, val_labels = fd_train_val_split(
            data["train_labels"], self.val_split, val_ratio=self.val_ratio, seed=self.split_seed,
            val_temporal_weeks=self.val_temporal_weeks,
            val_downsample_neg_rate=self.val_downsample_neg_rate,
        )
        test_labels = data["test_labels"]
        if self.data_fraction < 1.0:
            train_labels = subsample(train_labels, self.data_fraction)
            val_labels = subsample(val_labels, self.data_fraction)  # val too, so the time-series and trace splits stay aligned 1:1
        if self.test_data_fraction < 1.0:
            test_labels = subsample(test_labels, self.test_data_fraction)

        time_series = data["time_series"]
        cn = self.cells_used

        def cells_for(labels):
            raw = build_time_series_cells(labels, time_series, self.subtask, self.n_pre)
            scalars = build_scalar_features(raw, self.scalar_names)  # on full channels, before projection
            return _CellTensors(apply_channels(raw, self.channels), cn, scalars)

        self.train_set = cells_for(train_labels)
        self.val_set = cells_for(val_labels)
        self.test_set = cells_for(test_labels)
        self.val_labels_df = val_labels
        self.test_labels_df = test_labels

        y = self.train_set.labels
        n_pos = float((y == 1).sum())
        self.pos_weight = float((y == 0).sum() / n_pos) if n_pos > 0 else 1.0
        self.n_variates = self.train_set.n_var
        self.feature_dim = sum(
            int(self.train_set.cells[name]["target"][0].numel()) for name in self.cells_used
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False)

    def _loader(self, cellset: _CellTensors, shuffle: bool) -> DataLoader:
        return index_loader(len(cellset), cellset.collate, batch_size=self.batch_size,
                            shuffle=shuffle, num_workers=self.dataloader_num_workers)
