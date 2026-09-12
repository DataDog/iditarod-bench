from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from iditarod.config import FD_SUBTASKS

# Canary version-contrast cells, shared by every FD modality (time series, trace, ...).
BASELINE_PRE = "baseline_pre"
BASELINE_POST = "baseline_post"
NEW_POST = "new_post"
CELLS = (BASELINE_PRE, BASELINE_POST, NEW_POST)
# Position of each cell in the stacked per-instance arrays, so a name is written down once.
CELL_INDEX = {c: i for i, c in enumerate(CELLS)}

_SECONDS_PER_WEEK = 7 * 24 * 3600

# Data-level randomness (split, val downsampling, trace sampling), fixed so model seeds share one cache.
DEFAULT_SPLIT_SEED = 42


def fd_train_val_split(
    train_labels: pd.DataFrame,
    val_split: str = "temporal",
    *,
    val_ratio: float = 0.15,
    seed: int = DEFAULT_SPLIT_SEED,
    val_temporal_weeks: float = 2.0,
    val_downsample_neg_rate: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dispatch the train/val split by strategy (the test split is fixed on disk, untouched).
    ``service_disjoint`` = whole-service label-stratified random. ``temporal`` = trailing weeks."""
    if val_split == "service_disjoint":
        return service_disjoint_split(train_labels, val_ratio, seed)
    if val_split == "temporal":
        return temporal_val_split(train_labels, val_temporal_weeks, val_downsample_neg_rate, seed)
    raise ValueError(f"unknown val_split {val_split!r} (expected 'service_disjoint' or 'temporal')")


def service_disjoint_split(
    train_labels: pd.DataFrame, val_ratio: float, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Service-disjoint, label-stratified train/val split (whole services per side)."""
    n_splits = max(2, round(1 / val_ratio))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = train_labels["label"].astype(int).to_numpy()
    groups = train_labels["service"].to_numpy()
    train_idx, val_idx = next(sgkf.split(train_labels, y, groups=groups))
    return (
        train_labels.iloc[train_idx].reset_index(drop=True),
        train_labels.iloc[val_idx].reset_index(drop=True),
    )


def temporal_val_split(
    train_labels: pd.DataFrame,
    val_weeks: float,
    downsample_neg_rate: float | None,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Val = the last ``val_weeks`` of the train window by ``t0``, optionally downsampling val
    negatives to ``downsample_neg_rate`` (a raw temporal val is positive-starved)."""
    # Deterministic (stable t0/instance_id order + fixed seed) so the time-series and trace
    # datamodules produce identical splits, which the fusion datamodule asserts.
    df = train_labels.sort_values(["t0", "instance_id"]).reset_index(drop=True)
    cutoff = df["t0"].max() - val_weeks * _SECONDS_PER_WEEK
    is_val = df["t0"] >= cutoff
    train_df = df[~is_val].reset_index(drop=True)
    val_df = df[is_val].reset_index(drop=True)
    if downsample_neg_rate is not None:
        if not 0 < downsample_neg_rate < 1:
            raise ValueError(f"val_downsample_neg_rate must be in (0, 1), got {downsample_neg_rate}")
        pos = val_df[val_df["label"] == 1]
        neg = val_df[val_df["label"] == 0]
        n_neg = int(round(len(pos) * (1 - downsample_neg_rate) / downsample_neg_rate))
        if n_neg < len(neg):
            neg = neg.sample(n=n_neg, random_state=seed)
        val_df = pd.concat([pos, neg]).sort_values(["t0", "instance_id"]).reset_index(drop=True)
    return train_df, val_df


def active_cells(subtask: str) -> tuple[str, ...]:
    """The three version-contrast cells for every supported observation window."""
    if subtask not in FD_SUBTASKS:
        raise ValueError(f"Unknown subtask {subtask!r}; expected one of {tuple(FD_SUBTASKS)}")
    return CELLS
